"""Model v2 inference with ONNX Runtime: no PyTorch needed.

    pip install chessimg2pos      (onnxruntime, numpy, Pillow; no PyTorch)
    OnnxPredictorV2("board.onnx", "locator.onnx").predict("screenshot.png")
"""
import os

import numpy as np

from .grid import refine_board_grid
from .postprocess import decode, softmax
from .predictor_common import as_corners
from .preprocess import board_input, box_to_corners, corners_to_box, letterbox, load, refine_crop, to_array


class OnnxPredictorV2:
    def __init__(self, board_path, locator_path=None, legality=True, providers=None):
        try:
            import onnxruntime as ort
        except ImportError as e:
            raise ImportError(
                "chessimg2pos runs on ONNX Runtime, which is not installed: pip install onnxruntime"
            ) from e

        device = os.environ.get("CHESSIMG2POS_ONNX_DEVICE", "") if not providers else ""
        if device == "cuda":
            if hasattr(ort, "preload_dlls"):
                ort.preload_dlls()
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        elif device == "cpu":
            providers = ["CPUExecutionProvider"]
        elif device:
            raise ValueError("CHESSIMG2POS_ONNX_DEVICE must be cpu or cuda")
        providers = providers or ort.get_available_providers()
        options = None
        threads = os.environ.get("CHESSIMG2POS_ONNX_THREADS")
        if threads is not None:
            try:
                count = int(threads)
            except ValueError:
                count = 0
            if not 1 <= count <= 2_147_483_647:
                raise ValueError("ONNX thread count must be between 1 and 2147483647")
            options = ort.SessionOptions()
            options.intra_op_num_threads = count
            options.add_session_config_entry("session.intra_op.allow_spinning", "0")

        def open_session(path):
            session = ort.InferenceSession(path, sess_options=options, providers=providers)
            if device == "cuda":
                if "CUDAExecutionProvider" not in session.get_providers():
                    raise RuntimeError("ONNX Runtime could not initialize CUDA")
                session.disable_fallback()
            return session

        self.board = open_session(board_path)
        self.loc = open_session(locator_path) if locator_path else None
        self.legality = legality

    def _loc(self, imgs):
        xs, sides = zip(*(letterbox(i) for i in imgs))
        out = self.loc.run(None, {"image": np.stack([to_array(v) for v in xs])})[0]
        return [as_corners(o * s) for o, s in zip(out, sides)]

    def locate(self, imgs):
        crops, offs = zip(*(refine_crop(i, corners_to_box(c)) for i, c in zip(imgs, self._loc(imgs))))
        refined = self._loc(list(crops))
        return [
            refine_board_grid(img, [[x + ox, y + oy] for x, y in corners])
            for img, corners, (ox, oy) in zip(imgs, refined, offs)
        ]

    def predict_batch(self, images, boxes=None):
        imgs = [load(i) for i in images]
        if boxes is None:
            quads = self.locate(imgs) if self.loc is not None else [box_to_corners([0, 0, *i.size]) for i in imgs]
        else:
            quads = [box_to_corners(b) if len(b) == 4 and not hasattr(b[0], "__len__") else b for b in boxes]
        x = np.stack([to_array(board_input(i, q)) for i, q in zip(imgs, quads)])
        sq, ori = self.board.run(None, {"board": x})
        return [decode(softmax(s), softmax(o), q, self.legality) for s, o, q in zip(sq, ori, quads)]

    def predict(self, image, box=None):
        return self.predict_batch([image], None if box is None else [box])[0]
