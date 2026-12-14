"""Demo Gradio: phân loại một ảnh rác bằng các mô hình đã huấn luyện và so sánh bản đồ Grad-CAM.

Mô hình dùng trong demo là các checkpoint ``model.pt`` được lưu khi huấn luyện (100% dữ liệu, hạt giống
42; ``experiment.save_checkpoints``). Mỗi phương pháp được tìm lần lượt trong ``outputs/runs`` rồi
``outputs/runs_demo`` (nơi huấn luyện lại riêng checkpoint còn thiếu mà không đụng tới kết quả chính; đổi bằng
``demo.run_dirs``), nên demo vẫn chạy khi chỉ có một phần checkpoint; phương pháp nào thiếu thì được bỏ qua
và ghi chú trên giao diện.

Ảnh đầu vào đi qua đúng phép biến đổi dùng khi đánh giá (thu cạnh ngắn về ``image.pre_resize_short_side``,
đổi cạnh ngắn về ``image.eval_resize``, cắt giữa ``image.size``), nên mô hình thấy ảnh giống như lúc chấm
trên tập kiểm tra. Phần dự đoán (:class:`DemoPredictor`) tách khỏi giao diện để kiểm thử được mà không cần
Gradio.

Ba điểm cần biết khi đọc kết quả:

* **Độ tin cậy được hiệu chỉnh.** Ba cách tinh chỉnh được huấn luyện với làm mượt nhãn (ε = 0,1) nên xác suất
  gốc của chúng thấp hơn thực tế (trên tập kiểm tra: độ tin cậy trung bình khoảng 0,81 trong khi độ chính xác
  khoảng 0,94); LP (hồi quy logistic) không dùng làm mượt nhãn nên xác suất gốc cao hơn. Để so sánh được giữa
  các phương pháp, demo chia logit của mỗi mô hình cho một nhiệt độ T học trên tập kiểm định (temperature
  scaling, Guo và cộng sự, 2017). Phép này không đổi lớp dự đoán và không đổi bản đồ Grad-CAM.
* **Hai cách đưa ảnh về 224×224.** Mặc định là cắt vùng giữa như khi đánh giá (kết quả trên ảnh của tập kiểm
  tra trùng với báo cáo); cách thứ hai giữ gần như toàn bộ ảnh (cắt bớt nếu ảnh dài hơn tỉ lệ 4:3, rồi co về
  hình vuông, nằm trong phạm vi biến đổi của tăng cường dữ liệu lúc huấn luyện).
* **Hai cột chi phí.** "Suy luận" là thời gian một mô hình dự đoán một ảnh, đo ngay trên máy chạy demo (trung vị
  vài lần chạy, không gồm Grad-CAM). Trước khi mở giao diện, mỗi mô hình được chạy khởi động một lượt để lần bấm
  đầu không bị cộng chi phí khởi tạo GPU/thư viện; LoRA được cộng gộp (α/r)·B·A vào trọng số gốc ngay khi nạp
  (:func:`merge_lora`, kết quả không đổi), nên năm mô hình cùng kiến trúc ResNet-50 và suy luận tốn như nhau.
  "Huấn luyện" là thời gian mỗi lượt với 100% dữ liệu, trung bình các seed đã chạy (đọc từ ``result.json`` của
  thí nghiệm trên GPU Tesla T4, giống bảng chi phí trong báo cáo), không đo lại khi chạy demo.
"""

from __future__ import annotations

import csv
import shutil
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image

from .data import IMAGE_EXTS, eval_crop, load_split, resize_short_side, to_input
from .engine import load_logits
from .gradcam import GradCAM, overlay
from .model import build_model, merge_lora
from .utils import get_device, output_paths, read_json, run_name

DEMO_METHODS = ("scratch", "lp", "partial", "full", "lora")
PREP_CROP = "Cắt vùng giữa (giống khi đánh giá)"
PREP_FULL = "Giữ gần như toàn bộ ảnh (co về hình vuông)"
MAX_ASPECT = 4 / 3              # RandomResizedCrop lúc huấn luyện đổi tỉ lệ khung hình trong [3/4, 4/3]
NAMES = {"scratch": "Huấn luyện từ đầu", "lp": "Thăm dò tuyến tính (LP)", "partial": "Tinh chỉnh một phần",
         "full": "Tinh chỉnh toàn bộ", "lora": "LoRA"}
CLASS_VI = {"cardboard": "Bìa carton", "glass": "Thủy tinh", "metal": "Kim loại", "paper": "Giấy",
            "plastic": "Nhựa", "trash": "Rác khác"}
PREDICTED = "Lớp mà từng mô hình dự đoán"


def _demo_cfg(cfg) -> Dict:
    d = cfg.get("demo") or {}
    return {
        "fraction": float(d.get("fraction", 1.0)),
        "seed": int(d.get("seed", 42)),
        "methods": [str(m) for m in d.get("methods", DEMO_METHODS)],
        "run_dirs": [str(r) for r in d.get("run_dirs", ["runs", "runs_demo"])],
        "examples_per_class": int(d.get("examples_per_class", 2)),
    }


def find_checkpoint(cfg, method: str) -> Optional[Path]:
    """First ``<output_dir>/<run_dir>/<method>_f100_s42/model.pt`` that exists (see ``demo.run_dirs``)."""
    dc = _demo_cfg(cfg)
    out = Path(cfg.paths.output_dir)
    name = run_name(method, dc["fraction"], dc["seed"])
    for sub in dc["run_dirs"]:
        p = out / sub / name / "model.pt"
        if p.exists():
            return p
    return None


def class_label(cls: str) -> str:
    return CLASS_VI.get(cls, cls)


def _fmt(x: float, nd: int = 3) -> str:
    return f"{x:.{nd}f}".replace(".", ",")


def train_minutes(cfg, method: str, run_dir: Path):
    """(mean training minutes per run, number of runs) of ``method`` at the demo's training fraction,
    over the seeds of ``experiment.seeds`` found next to the demo checkpoint (as in the report's cost
    table; LP at 100% has one run). Falls back to the checkpoint's own run; (None, 0) if no result."""
    dc = _demo_cfg(cfg)
    secs = []
    for s in cfg.experiment.seeds:
        f = run_dir.parent / run_name(method, dc["fraction"], int(s)) / "result.json"
        if f.exists():
            v = read_json(f).get("train_seconds")
            if v is not None:
                secs.append(float(v))
    if not secs and (run_dir / "result.json").exists():
        v = read_json(run_dir / "result.json").get("train_seconds")
        if v is not None:
            secs.append(float(v))
    return (float(np.mean(secs)) / 60.0, len(secs)) if secs else (None, 0)


def fmt_minutes(minutes: Optional[float]) -> str:
    """'20 giây' under a minute, else '4,1 phút'; '—' when unknown."""
    if minutes is None:
        return "—"
    return f"{minutes * 60:.0f} giây" if minutes < 1 else f"{minutes:.1f} phút".replace(".", ",")


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    """Temperature T minimising the negative log-likelihood of softmax(logits / T) (Guo et al., 2017)."""
    from scipy.optimize import minimize_scalar

    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)

    def nll(t: float) -> float:
        a = z / t
        a = a - a.max(1, keepdims=True)
        return float(-(a[np.arange(len(y)), y] - np.log(np.exp(a).sum(1))).mean())

    return float(minimize_scalar(nll, bounds=(0.05, 20.0), method="bounded").x)


def apply_temperature(prob: np.ndarray, t: float) -> np.ndarray:
    """softmax(z / T) computed from p = softmax(z): p^(1/T), renormalised."""
    lp = np.log(np.clip(np.asarray(prob, dtype=np.float64), 1e-300, None)) / float(t)
    lp -= lp.max()
    q = np.exp(lp)
    return q / q.sum()


class DemoPredictor:
    """Load every available checkpoint once; ``predict`` runs all of them on one image."""

    def __init__(self, cfg, device: Optional[str] = None, verbose: bool = True):
        self.cfg = cfg
        self.classes = list(cfg.classes)
        self.device = get_device(device or cfg.runtime.device)
        self.crop = eval_crop(cfg)
        self.pre = cfg.image.pre_resize_short_side
        self.models: Dict[str, torch.nn.Module] = {}
        self.cams: Dict[str, GradCAM] = {}
        self.info: Dict[str, Dict] = {}
        self.missing: List[str] = []
        for m in _demo_cfg(cfg)["methods"]:
            path = find_checkpoint(cfg, m)
            if path is None:
                self.missing.append(m)
                continue
            # weights=None: no ImageNet download, the checkpoint holds every weight (LoRA adapters too)
            model = build_model(m, len(self.classes), None, int(cfg.model.lora_r), float(cfg.model.lora_alpha))
            model.load_state_dict(torch.load(path, map_location="cpu"))
            if m == "lora":
                merge_lora(model)             # plain ResNet-50 again: same prediction, same cost as the others
            model = model.to(self.device).eval()
            self.models[m] = model
            self.cams[m] = GradCAM(model)
            res = path.parent / "result.json"
            f1 = None
            if res.exists():
                f1 = read_json(res).get("metrics", {}).get("test", {}).get("macro_f1")
            t = 1.0
            val = path.parent / "predictions_val.csv"
            if val.exists():
                _, y_val, z_val = load_logits(path.parent, "val")
                t = fit_temperature(z_val, y_val)
            minutes, n_runs = train_minutes(cfg, m, path.parent)
            self.info[m] = {"path": str(path), "test_macro_f1": f1, "temperature": t,
                            "train_minutes": minutes, "train_runs": n_runs}
            if verbose:
                print(f"[demo] {NAMES[m]}: {path} (T = {t:.3f})")
        if verbose and self.missing:
            print(f"[demo] không tìm thấy checkpoint của: {', '.join(NAMES[m] for m in self.missing)}")
        self._warmup()

    def _sync(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def _warmup(self, rounds: int = 2) -> None:
        """Run every model (prediction and Grad-CAM) on a blank image before the first request, so that
        one-off costs (GPU context, kernel loading, memory allocation) are not timed as inference."""
        size = int(self.cfg.image.size)
        x = torch.zeros(1, 3, size, size, device=self.device)
        for _ in range(rounds):
            for m, model in self.models.items():
                with torch.no_grad():
                    model(x)
                self.cams[m](x)
        self._sync()

    def inference_ms(self, m: str, x: torch.Tensor, repeats: int = 3) -> float:
        """Median wall-clock time (ms) of one prediction (forward pass, no Grad-CAM) on ``x``."""
        times = []
        model = self.models[m]
        for _ in range(repeats):
            self._sync()
            t0 = time.perf_counter()
            with torch.no_grad():
                model(x)
            self._sync()
            times.append((time.perf_counter() - t0) * 1000.0)
        return float(np.median(times))

    @property
    def methods(self) -> List[str]:
        return list(self.models)

    def preprocess(self, image: Image.Image, full: bool = False):
        """Returns (224×224 PIL image shown to the models, input tensor). Default: the deterministic
        centre crop of the test set. ``full``: keep (almost) the whole image: centre-crop only what
        exceeds a 4:3 aspect ratio, then resize to a square."""
        img = resize_short_side(image.convert("RGB"), self.pre)
        if full:
            w, h = img.size
            if max(w, h) > MAX_ASPECT * min(w, h):
                if w > h:
                    nw = round(h * MAX_ASPECT)
                    img = img.crop(((w - nw) // 2, 0, (w - nw) // 2 + nw, h))
                else:
                    nh = round(w * MAX_ASPECT)
                    img = img.crop((0, (h - nh) // 2, w, (h - nh) // 2 + nh))
            size = int(self.cfg.image.size)
            img = T.Resize((size, size))(img)
        else:
            img = self.crop(img)
        x = torch.from_numpy(np.array(img, dtype=np.uint8)).permute(2, 0, 1).unsqueeze(0).contiguous()
        return img, to_input(x, self.device)

    def predict(self, image: Image.Image, target: Optional[int] = None, alpha: float = 0.45,
                calibrate: bool = True, full: bool = False) -> Dict:
        """Run every model. ``target``: class index to explain (None: each model's own prediction).
        ``calibrate``: temperature-scaled probabilities (same predicted class, same Grad-CAM map)."""
        crop, x = self.preprocess(image, full)
        out = {"crop": crop, "methods": {}, "calibrated": calibrate, "full": full}
        for m, cam in self.cams.items():
            ms = self.inference_ms(m, x)
            heat, prob = cam(x, target)
            if calibrate:
                prob = apply_temperature(prob, self.info[m]["temperature"])
            pred = int(prob.argmax())
            out["methods"][m] = {
                "probs": {self.classes[k]: float(prob[k]) for k in range(len(self.classes))},
                "pred": pred, "conf": float(prob[pred]), "ms": ms,
                "overlay": (overlay(crop, heat, alpha) * 255).astype(np.uint8),
            }
        return out

    def summary_markdown(self, result: Dict, target: Optional[int]) -> str:
        """Short Vietnamese summary: agreement between models and one line per model."""
        res = result["methods"]
        if not res:
            return "Chưa có mô hình nào được nạp."
        votes: Dict[int, List[str]] = {}
        for m, r in res.items():
            votes.setdefault(r["pred"], []).append(m)
        top, who = max(votes.items(), key=lambda kv: len(kv[1]))
        lines = [f"### {len(who)}/{len(res)} mô hình dự đoán: **{class_label(self.classes[top])}**", ""]
        lines += ["| Phương pháp | Dự đoán | Độ tin cậy | Suy luận | Huấn luyện |", "| --- | --- | --- | --- | --- |"]
        for m, r in res.items():
            lines.append(f"| {NAMES[m]} | {class_label(self.classes[r['pred']])} | {r['conf'] * 100:.0f}% | "
                         f"{r['ms']:.0f} ms | {fmt_minutes(self.info[m].get('train_minutes'))} |")
        lines += ["", "Suy luận: thời gian dự đoán một ảnh trên máy này (trung vị 3 lần, không gồm Grad-CAM); năm mô hình "
                  "cùng kiến trúc ResNet-50 (LoRA đã cộng gộp vào trọng số gốc) nên xấp xỉ nhau. Huấn luyện: thời gian "
                  "mỗi lượt với 100% dữ liệu, trung bình các seed (LP: 1 lượt), đo trên GPU Tesla T4 khi làm thí nghiệm."]
        expl = "lớp mà từng mô hình dự đoán" if target is None else f"lớp **{class_label(self.classes[target])}**"
        lines += ["", f"Bản đồ Grad-CAM giải thích cho {expl}; vùng màu đỏ tác động mạnh nhất đến điểm số của lớp đó."]
        if result.get("calibrated"):
            ts = ", ".join(f"{NAMES[m]} {_fmt(self.info[m]['temperature'], 2)}" for m in res)
            lines += ["", "Độ tin cậy đã được hiệu chỉnh bằng nhiệt độ T học trên tập kiểm định (" + ts + "), để so "
                      "sánh được giữa các phương pháp."]
        else:
            lines += ["", "Độ tin cậy gốc: ba cách tinh chỉnh dùng làm mượt nhãn nên xác suất thường thấp hơn thực tế, "
                      "còn LP thì không; vì vậy không nên so độ tin cậy gốc giữa các phương pháp."]
        if self.missing:
            lines += ["", "Chưa có checkpoint của: " + ", ".join(NAMES[m] for m in self.missing) + "."]
        return "\n".join(lines)


# --------------------------------------------------------------------------------------
# Example images
# --------------------------------------------------------------------------------------


def prepare_examples(cfg, verbose: bool = True) -> List[str]:
    """Copy a few test images into ``<output_dir>/demo/examples`` once (kept on Drive for later sessions):
    ``demo.examples_per_class`` random images per class plus the images discussed in the report's
    Grad-CAM section. Returns their paths; an empty list if the dataset cannot be found."""
    dc = _demo_cfg(cfg)
    folder = Path(cfg.paths.output_dir) / "demo" / "examples"
    existing = sorted(str(p) for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTS) if folder.exists() else []
    if existing:
        return existing
    try:
        df = load_split(cfg, with_paths=True)
    except Exception as e:  # noqa: BLE001 - the demo still works with uploads only
        if verbose:
            print(f"[demo] không tạo được ảnh ví dụ ({e}); vẫn có thể tải ảnh lên.")
        return []
    test = df[df["split"] == "test"]
    rng = np.random.default_rng(0)
    picks = []
    for k, cls in enumerate(cfg.classes):
        rows = test[test["label"] == k]
        n = min(dc["examples_per_class"], len(rows))
        for i in sorted(rng.choice(len(rows), n, replace=False)):
            picks.append((rows.iloc[int(i)], "vi_du"))
    hard = _hard_examples(cfg)                    # images shown in the report's Grad-CAM figures
    for _, row in test[test["rel"].isin(hard)].iterrows():
        picks.append((row, "kho"))
    folder.mkdir(parents=True, exist_ok=True)
    seen = set()
    for row, kind in picks:
        if row["rel"] in seen:
            continue
        seen.add(row["rel"])
        stem = Path(row["rel"]).stem
        dst = folder / f"{kind}_{stem}{Path(row['path']).suffix.lower()}"
        shutil.copyfile(row["path"], dst)          # original bytes: the model sees exactly the test image
    if verbose:
        print(f"[demo] đã chép {len(seen)} ảnh ví dụ vào {folder}")
    return sorted(str(p) for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTS)


def _hard_examples(cfg) -> List[str]:
    """Test images from the Grad-CAM groups 'transfer methods disagree' and 'every method wrong'."""
    gc_dir = output_paths(cfg)["analysis"] / "gradcam"
    out = []
    for name, rows in (("tl_bat_dong", (1, 3, 8)), ("tat_ca_sai", (2, 5))):
        f = gc_dir / f"{name}.csv"
        if not f.exists():
            continue
        with open(f, encoding="utf-8") as fh:
            recs = list(csv.DictReader(fh))
        out += [recs[r - 1]["rel"] for r in rows if r <= len(recs)]
    return out


# --------------------------------------------------------------------------------------
# Centre crop vs (almost) whole image on the test set
# --------------------------------------------------------------------------------------


def compare_preprocessing(cfg, predictor: Optional[DemoPredictor] = None, batch_size: int = 32,
                          verbose: bool = True) -> Dict:
    """Macro-F1 and accuracy of every demo model on the TrashNet test split with both ways of making
    the 224×224 input. The centre crop reproduces the report; the other mode is what the demo offers
    for photos whose object is near the border. Saved to ``<output_dir>/demo/preprocess_compare.json``."""
    from sklearn.metrics import accuracy_score, f1_score

    from .utils import write_json

    pred = predictor or DemoPredictor(cfg, verbose=verbose)
    df = load_split(cfg, with_paths=True)
    test = df[df["split"] == "test"].reset_index(drop=True)
    y = test["label"].to_numpy()
    out: Dict[str, Dict] = {m: {} for m in pred.methods}
    for mode, full in (("crop", False), ("full", True)):
        xs = []
        for path in test["path"]:
            with Image.open(path) as im:
                xs.append(pred.preprocess(im, full)[1])
        x = torch.cat(xs)
        for m, model in pred.models.items():
            with torch.no_grad():
                p = torch.cat([model(x[i:i + batch_size]).argmax(1).cpu() for i in range(0, len(x), batch_size)]).numpy()
            out[m][mode] = {"macro_f1": float(f1_score(y, p, average="macro")), "accuracy": float(accuracy_score(y, p))}
    folder = Path(cfg.paths.output_dir) / "demo"
    folder.mkdir(parents=True, exist_ok=True)
    write_json(folder / "preprocess_compare.json", out)
    if verbose:
        print(f"| Phương pháp | Macro-F1, {PREP_CROP} | Macro-F1, {PREP_FULL} | Độ chính xác (cắt / toàn bộ) |")
        print("| --- | --- | --- | --- |")
        for m, r in out.items():
            print(f"| {NAMES[m]} | {_fmt(r['crop']['macro_f1'])} | {_fmt(r['full']['macro_f1'])} | "
                  f"{_fmt(r['crop']['accuracy'])} / {_fmt(r['full']['accuracy'])} |")
    return out


# --------------------------------------------------------------------------------------
# Gradio interface
# --------------------------------------------------------------------------------------

CSS = """
.method-card {border: 1px solid #dedcd6; border-radius: 10px; padding: 6px;}
footer {display: none !important;}
"""


def build_demo(cfg, predictor: Optional[DemoPredictor] = None, examples: Optional[Sequence[str]] = None):
    """The Gradio Blocks app (not launched)."""
    import gradio as gr

    pred = predictor or DemoPredictor(cfg)
    if examples is None:
        examples = prepare_examples(cfg)
    easy = [e for e in examples if not Path(e).name.startswith("kho_")]
    hard = [e for e in examples if Path(e).name.startswith("kho_")]
    methods = pred.methods
    choices = [PREDICTED] + [class_label(c) for c in pred.classes]

    # ----------------------------------------------------------------------------------
    # Nếu muốn dùng lại các tùy chọn 'Cách đưa ảnh về 224x224' (prep),
    # 'Hiệu chỉnh độ tin cậy' (calibrate), hoặc ảnh 'crop' 224x224,
    # hãy bỏ comment các đoạn code tương ứng bên dưới.
    # ----------------------------------------------------------------------------------
    # def run(image, target_name, alpha, prep, calibrate):
    def run(image, target_name, alpha):
        if image is None:                         # image cleared: reset the outputs
            # Gốc (có ảnh crop): return [None, "Kết quả sẽ hiện ở đây."] + [None, None] * len(methods)
            return ["Kết quả sẽ hiện ở đây."] + [None, None] * len(methods)
        target = None if target_name == PREDICTED else choices.index(target_name) - 1
        # Gốc: r = pred.predict(image, target, float(alpha), bool(calibrate), prep == PREP_FULL)
        r = pred.predict(image, target, float(alpha), calibrate=True, full=False)
        # Gốc: outs = [r["crop"], pred.summary_markdown(r, target)]
        outs = [pred.summary_markdown(r, target)]
        for m in methods:
            rm = r["methods"][m]
            outs += [rm["overlay"], {class_label(c): p for c, p in rm["probs"].items()}]
        return outs

    with gr.Blocks(title="Demo phân loại rác thải", theme=gr.themes.Soft(), css=CSS) as demo:
        gr.Markdown(
            "# Phân loại rác thải bằng học chuyển giao (ResNet-50) và Grad-CAM\n"
            "Tải lên, chụp bằng webcam hoặc chọn một ảnh ví dụ. Mỗi phương pháp dự đoán 1 trong 6 lớp (bìa "
            "carton, thủy tinh, kim loại, giấy, nhựa, rác khác) và vẽ bản đồ Grad-CAM cho thấy vùng ảnh mà mô "
            "hình dựa vào. Các mô hình được huấn luyện trên 100% tập huấn luyện TrashNet (hạt giống 42); ảnh "
            "TrashNet chụp một vật trên nền trắng, nên ảnh chụp ngoài thực tế có thể bị phân loại kém hơn.")
        with gr.Row():
            with gr.Column(scale=1, min_width=300):
                inp = gr.Image(type="pil", label="Ảnh đầu vào", sources=["upload", "webcam", "clipboard"], height=300)
                # Tùy chọn cách cắt ảnh (đã comment ẩn, mặc định cắt vùng giữa như lúc đánh giá):
                # prep = gr.Radio([PREP_CROP, PREP_FULL], value=PREP_CROP, label="Cách đưa ảnh về 224×224",
                #                 info="Ảnh chụp có vật nằm sát mép thì nên chọn cách thứ hai.")
                # Tùy chọn hiệu chỉnh nhiệt độ T (đã comment ẩn, mặc định luôn bật calibrate=True):
                # calibrate = gr.Checkbox(value=True, label="Hiệu chỉnh độ tin cậy (nhiệt độ T học trên tập kiểm định)")
                target = gr.Dropdown(choices, value=PREDICTED, label="Grad-CAM giải thích cho")
                alpha = gr.Slider(0.2, 0.8, value=0.45, step=0.05, label="Độ đậm của bản đồ nhiệt")
                btn = gr.Button("Phân loại", variant="primary")
            # Tùy chọn hiển thị ảnh vuông mô hình nhận vào 224x224 (đã comment ẩn):
            # with gr.Column(scale=1, min_width=300):
            #     crop = gr.Image(label="Ảnh mô hình nhận vào (224×224)", interactive=False, height=300)
            with gr.Column(scale=2, min_width=360):
                summary = gr.Markdown("Kết quả sẽ hiện ở đây.")
        # Gốc: outs = [crop, summary]
        outs = [summary]
        with gr.Row(equal_height=True):
            for m in methods:
                f1 = pred.info[m]["test_macro_f1"]
                head = f"**{NAMES[m]}**" + (f"<br>Macro-F1 kiểm tra của mô hình này: {_fmt(f1)}" if f1 is not None else "")
                with gr.Column(min_width=180, elem_classes="method-card"):
                    gr.Markdown(head)
                    img = gr.Image(label="Grad-CAM", interactive=False, show_label=False, height=220)
                    lab = gr.Label(num_top_classes=3, show_label=False)
                    outs += [img, lab]
        if easy:
            gr.Examples(examples=[[e] for e in easy], inputs=[inp], label="Ảnh ví dụ ngẫu nhiên từ tập kiểm tra",
                        examples_per_page=12)
        if hard:
            gr.Examples(examples=[[e] for e in hard], inputs=[inp], label="Ảnh khó đã phân tích trong báo cáo "
                        "(mục Giải thích bằng Grad-CAM)", examples_per_page=12)
        gr.Markdown("Đồ án môn Xử lý ảnh và thị giác máy tính (CS2203). Mã nguồn: thư mục `waste-tl-compare`.")
        # Gốc: ev = dict(fn=run, inputs=[inp, target, alpha, prep, calibrate], outputs=outs)
        ev = dict(fn=run, inputs=[inp, target, alpha], outputs=outs)
        btn.click(**ev)
        inp.change(**ev)
        target.change(**ev)
        # for c in (target, prep, calibrate):
        #     c.change(**ev)
        alpha.release(**ev)
    return demo


def launch(cfg, share: bool = False, server_port: Optional[int] = None, server_name: Optional[str] = None):
    demo = build_demo(cfg)
    return demo.launch(share=share, server_port=server_port, server_name=server_name)
