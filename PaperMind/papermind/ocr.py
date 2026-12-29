"""PP-OCRv5 native Paddle worker. Isolated from the PyTorch runtime."""

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import paddle
import yaml

from papermind.geometry import rectify

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "vendor"))
from ppocr.modeling.architectures import build_model  # noqa: E402
from ppocr.postprocess.db_postprocess import DBPostProcess  # noqa: E402
from ppocr.postprocess.rec_postprocess import CTCLabelDecode  # noqa: E402

DICT = ROOT / "vendor/ppocr/utils/dict/ppocrv5_dict.txt"
RECOG = ROOT / "models/PP-OCRv5_mobile_rec_pretrained.pdparams"
DET = ROOT / "models/PP-OCRv5_mobile_det_infer/inference"


def resize_line(crop):
    h, w = crop.shape[:2]
    width = max(8, round(w * 48 / h))
    # Do not silently drop long text. Keep a little right padding for batching.
    target = max(320, ((width + 63) // 64) * 64)
    x = np.zeros((3, 48, target), np.float32)
    x[:, :, :width] = cv2.resize(crop, (width, 48)).transpose(2, 0, 1) / 127.5 - 1
    return x


class Recognizer:
    def __init__(self, head=None):
        config = yaml.safe_load(
            (ROOT / "vendor/configs/rec/PP-OCRv5/PP-OCRv5_mobile_rec.yml").read_text()
        )
        self.decoder = CTCLabelDecode(
            character_dict_path=str(DICT), use_space_char=True
        )
        n = len(self.decoder.character)
        arch = config["Architecture"]
        arch["Head"]["out_channels_list"] = {
            "CTCLabelDecode": n,
            "NRTRLabelDecode": n + 3,
        }
        self.net = build_model(arch)
        state = paddle.load(str(RECOG))
        missing, _ = self.net.set_state_dict(state)
        if missing:
            raise RuntimeError(f"Missing weights: {missing[:3]}")
        self.fc = self.net.head.ctc_head.fc
        if head:
            mismatch = self.fc.set_state_dict(paddle.load(str(head)))
            if any(mismatch):
                raise ValueError("Incompatible CTC checkpoint")
        self.net.eval()
        # Merge the training-time convolution branches for inference.
        for layer in list(self.net.backbone.sublayers()):
            if hasattr(layer, "rep"):
                layer.rep()

    @paddle.no_grad()
    def features(self, batch):
        x = paddle.to_tensor(np.stack(batch))
        return self.net.head.ctc_encoder(self.net.backbone(x))

    @paddle.no_grad()
    def predict(self, crops, with_visual=False):
        groups = {}
        result = [None] * len(crops)
        for i, crop in enumerate(crops):
            x = resize_line(crop)
            groups.setdefault(x.shape[-1], []).append((i, x))
        for group in groups.values():
            for j in range(0, len(group), 8):
                idx, inputs = zip(*group[j : j + 8])
                encoded = self.features(inputs)
                visual = encoded.numpy().mean(1) if with_visual else None
                probs = paddle.nn.functional.softmax(self.fc(encoded), axis=2)
                for pos, (i, (text, score)) in enumerate(
                    zip(idx, self.decoder(probs.numpy()), strict=True)
                ):
                    result[i] = (text, float(score))
                    if with_visual:
                        result[i] += (visual[pos].tolist(),)
        return result


class Detector:
    def __init__(self):
        cfg = paddle.inference.Config(str(DET) + ".json", str(DET) + ".pdiparams")
        cfg.disable_gpu()
        cfg.disable_glog_info()
        cfg.set_cpu_math_library_num_threads(4)
        self.model = paddle.inference.create_predictor(cfg)
        self.decode = DBPostProcess(
            thresh=0.3, box_thresh=0.6, max_candidates=1000, unclip_ratio=1.5
        )

    def predict(self, im):
        h, w = im.shape[:2]
        s = min(1.0, 1600 / max(w, h))
        nh, nw = [max(32, round(d * s / 32) * 32) for d in (h, w)]
        x = cv2.resize(im, (nw, nh)).astype("float32") / 255.0
        x = (x - np.float32([0.485, 0.456, 0.406])) / np.float32([0.229, 0.224, 0.225])
        inp = self.model.get_input_handle(self.model.get_input_names()[0])
        inp.copy_from_cpu(np.ascontiguousarray(x.transpose(2, 0, 1)[None]))
        self.model.run()
        out = self.model.get_output_handle(
            self.model.get_output_names()[0]
        ).copy_to_cpu()
        p = self.decode({"maps": out}, np.array([[h, w, nh / h, nw / w]]))[0]["points"]
        return sorted(
            [
                q.astype(float).tolist()
                for q in p
                if cv2.contourArea(q.astype("float32")) > 10
                and cv2.isContourConvex(q.astype("float32"))
            ],
            key=lambda q: (q[0][1], q[0][0]),
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--head", type=Path)
    parser.add_argument("--visual", action="store_true")
    parser.add_argument("images", nargs="+", type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    det, rec = Detector(), Recognizer(args.head)
    for path in args.images:
        start = time.perf_counter()
        im = cv2.imread(str(path))
        quads = det.predict(im)
        preds = rec.predict([rectify(im, q) for q in quads], with_visual=args.visual)
        lines = [
            {
                "quad": q,
                "text": pred[0],
                "score": pred[1],
                **({"visual": pred[2]} if args.visual else {}),
            }
            for q, pred in zip(quads, preds, strict=True)
        ]
        (args.out / (path.stem + ".json")).write_text(
            json.dumps(lines, ensure_ascii=False, indent=2)
        )
        print(path.name, len(lines), round(time.perf_counter() - start, 3), flush=True)


if __name__ == "__main__":
    main()
