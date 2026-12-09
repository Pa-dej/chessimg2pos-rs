"""Fit the ONNX square classifier to the supplied Duolingo piece sprites."""

import argparse
from io import BytesIO
from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory

import numpy as np
import onnx
from onnx import compose
import onnxruntime as ort
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "python" / "src"))

from chessimg2pos.v2.fen import CLASSES, to_indices
from chessimg2pos.v2.onnx_predictor import OnnxPredictorV2
from chessimg2pos.v2.preprocess import board_input, crop_board, to_array

PIECES = dict(zip("KQRBNP", ("king", "queen", "rook", "bishop", "knight", "pawn")))
PALETTES = [
    ((250, 250, 249), (229, 233, 234)),
    ((239, 249, 253), (185, 210, 221)),
    ((238, 238, 210), (118, 150, 86)),
    ((239, 217, 180), (181, 136, 99)),
    ((72, 81, 87), (48, 57, 63)),
]
DARK_PALETTES = [
    ((32, 49, 57), (18, 30, 38)),
    ((28, 43, 47), (12, 21, 28)),
    ((44, 64, 74), (23, 35, 44)),
    ((60, 67, 73), (34, 41, 46)),
    ((65, 65, 73), (5, 6, 9)),
]
PHOTO_PALETTES = [
    ((230, 225, 215), (204, 199, 189)),
    ((248, 244, 231), (217, 211, 200)),
    ((185, 184, 181), (157, 157, 154)),
]
USER_RENDERS = (
    "RNBK1BNR/PPP1PPPP/8/3P4/Q7/n7/pppppppp/r1bkqbnr",
    "5rk1/pp6/2bBq1Pp/2P5/8/1P4R1/P2P1P2/Q5K1",
    "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/2N2N2/PPPP1PPP/R1BQK2R",
)
KNIGHT_COLORS = "2kr1b1r/ppp1qppp/2p5/4Pb2/3N2n1/8/PPP2PPP/RNBQ1RK1"
REPORTED_POSITION = "1k2r2r/pp1q1pp1/2p5/5b2/3P4/2NQR1P1/PP5P/4R1K1"
BLACK_AT_BOTTOM = "5rk1/pp4p1/2p5/8/5q2/2Q5/PPP2PPP/3R2K1"
OTHER_STYLE = len(CLASSES)


def load_sprites(directory):
    sprites = {}
    for symbol in CLASSES[1:]:
        color = "white" if symbol.isupper() else "black"
        with Image.open(directory / f"{color}-{PIECES[symbol.upper()]}.png") as sprite:
            sprites[symbol] = sprite.convert("RGBA")
    return sprites


def reference_sprites():
    with Image.open(ROOT / "web" / "src" / "arcade-tiles.png") as atlas:
        light, dark = np.split(np.asarray(atlas.convert("RGB")), 2, axis=0)
    sprites = {}
    for index, symbol in enumerate(CLASSES[1:], 1):
        tile = slice(16 * index, 16 * (index + 1))
        opaque = np.all(light[:, tile] == dark[:, tile], axis=-1)
        sprites[symbol] = Image.fromarray(
            np.dstack((light[:, tile], (255 * opaque).astype(np.uint8)))
        )
    return sprites


def diagram_sprites():
    for path in (Path("C:/Windows/Fonts/seguisym.ttf"), Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")):
        if path.is_file():
            font = ImageFont.truetype(str(path), 59)
            break
    else:
        return reference_sprites()
    sprites = {}
    for symbol, glyph in zip("KQBNRPkqbnrp", "♔♕♗♘♖♙♚♛♝♞♜♟"):
        sprite = Image.new("RGBA", (72, 72))
        ImageDraw.Draw(sprite).text((36, 36), glyph, fill=(19, 20, 22), font=font, anchor="mm")
        sprites[symbol] = sprite
    return sprites


def random_position(rng, *, empty_outer_rank=False):
    board = ["1"] * 64
    available = list(range(8 if empty_outer_rank else 0, 64))
    for color in (str.upper, str.lower):
        for symbol in "k" + "".join(
            symbol * rng.randint(0, count) for symbol, count in zip("qrbnp", (1, 2, 2, 2, 8))
        ):
            square = rng.choice(available if symbol != "p" else [s for s in available if 8 <= s < 56])
            board[square] = color(symbol)
            available.remove(square)
    return board


def camera_effects(board, rng):
    side = board.width
    corners = ((0, 0), (0, side), (side, side), (side, 0))
    # Model the residual skew left after the locator's perspective correction.
    quad = [value + rng.uniform(-0.035, 0.035) * side for corner in corners for value in corner]
    board = board.transform(board.size, Image.Transform.QUAD, quad, Image.Resampling.BILINEAR)
    if rng.random() < 0.75:
        board = ImageEnhance.Color(board).enhance(rng.uniform(0, 0.8))
    pixels = np.array(board, dtype=np.float32)
    exposure = rng.uniform(0.82, 1.12)
    cast = np.asarray([rng.uniform(-13, 17) for _ in range(3)])
    shadow = np.linspace(rng.uniform(-20, 10), rng.uniform(-20, 10), side, dtype=np.float32)
    noise = np.random.default_rng(rng.getrandbits(32)).normal(0, rng.uniform(0, 6), (side, side, 1))
    pixels = pixels * exposure + cast + shadow[None, :, None] + noise
    return Image.fromarray(pixels.clip(0, 255).astype(np.uint8))


def render(sprites, position, rng, palettes, dark_pieces=False, clipped_rank=None, camera=False):
    cell = rng.choice((16, 20, 24, 28, 32, 42, 50, 64, 80))
    size = 8 * cell
    light, dark = rng.choice(palettes)
    scale = rng.uniform(0.78, 1.08)
    sprite_size = round(cell * scale)
    tiles = {
        piece: sprite.resize((sprite_size, sprite_size), Image.Resampling.LANCZOS)
        for piece, sprite in sprites.items()
    }
    if dark_pieces:
        white_gain = rng.uniform(0.58, 1.16)
        black_gain = rng.uniform(0.46, 1.22)
        outline = rng.uniform(0.0, 0.94)
        outline_shade = rng.randint(114, 173)
        rim = (outline_shade, outline_shade + 24, outline_shade + 36)
        for piece, tile in tiles.items():
            alpha = tile.getchannel("A")
            gain = white_gain if piece.isupper() else black_gain
            gain *= rng.uniform(0.92, 1.08)
            colored = ImageEnhance.Brightness(tile.convert("RGB")).enhance(gain)
            colored.putalpha(alpha)
            if piece.islower():
                edge = Image.new("RGBA", tile.size, rim)
                edge.putalpha(alpha.filter(ImageFilter.MaxFilter(3)).point(lambda value: round(value * outline)))
                colored = Image.alpha_composite(edge, colored)
            tiles[piece] = colored
    if camera and not dark_pieces and rng.random() < 0.65:
        # In a bright photo the white pieces can be close to the board color.
        blend = rng.uniform(0.06, 0.42)
        tone = rng.choice((light, dark))
        for piece in PIECES:
            tile = tiles[piece]
            faded = Image.blend(tile.convert("RGB"), Image.new("RGB", tile.size, tone), blend)
            faded.putalpha(tile.getchannel("A"))
            tiles[piece] = faded
    board = Image.new("RGB", (size, size))
    draw = ImageDraw.Draw(board)
    highlight = rng.randrange(64) if camera and rng.random() < 0.7 else -1
    for square, piece in enumerate(position):
        row, file = divmod(square, 8)
        x, y = file * cell, row * cell
        shade = rng.randint(-5, 5)
        background = tuple(max(0, min(255, v + shade)) for v in (light, dark)[(row + file) % 2])
        if square == highlight:
            background = tuple((3 * value + tint) // 4 for value, tint in zip(background, (80, 148, 151)))
        board.paste(background, (x, y, x + cell, y + cell))
        if camera and piece == "1" and rng.random() < 0.08:
            cx, cy = x + cell / 2, y + cell / 2
            radius = cell * rng.uniform(0.06, 0.12)
            marker = tuple(min(255, value + 24) for value in background)
            draw.ellipse((cx - radius, cy - radius, cx + radius, cy + radius), fill=marker)
    for square, piece in enumerate(position):
        if piece != "1":
            row, file = divmod(square, 8)
            offset = (cell - sprite_size) // 2
            tile = tiles[piece]
            board.paste(tile, (file * cell + offset, row * cell + offset), tile)
    if rng.random() < 0.45:
        board = board.convert("L").convert("RGB")
    if rng.random() < 0.35:
        board = board.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.2, 0.9)))
    if rng.random() < 0.3:
        buffer = BytesIO()
        board.save(buffer, "JPEG", quality=rng.randint(65, 95))
        buffer.seek(0)
        with Image.open(buffer) as compressed:
            board = compressed.convert("RGB")
    if clipped_rank is not None:
        # A refined crop fills the portion beyond the screenshot with black.
        height = round(cell * rng.uniform(0.20, 0.47))
        top = 0 if clipped_rank == 0 else size - height
        board.paste((0, 0, 0), (0, top, size, top + height))
    box = [0, 0, size, size]
    crop = crop_board(board, [v + rng.uniform(-0.18, 0.18) * cell for v in box])
    return camera_effects(crop, rng) if camera else crop


def samples(sprites, seed, count, palettes, position=None, *, dark_pieces=False, clipped=False, camera=False):
    rng = random.Random(seed)
    for _ in range(count):
        board = random_position(rng, empty_outer_rank=clipped) if position is None else list(position)
        reverse = rng.randrange(2)
        if reverse:
            board.reverse()
        clipped_rank = 7 if reverse else 0
        image = render(sprites, board, rng, palettes, dark_pieces, clipped_rank if clipped else None, camera)
        yield image, [CLASSES.index(piece) for piece in board]


class TileClassifier(nn.Module):
    """Classify a square from its pixels, including an out-of-style class."""

    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(3, 24, 5, stride=2, padding=2), nn.BatchNorm2d(24), nn.ReLU(),
            nn.Conv2d(24, 40, 3, stride=2, padding=1), nn.BatchNorm2d(40), nn.ReLU(),
            nn.Conv2d(40, 64, 3, stride=2, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Flatten(), nn.Linear(64 * 4 * 4, OTHER_STYLE + 1),
        )

    def forward(self, tiles):
        return self.layers(tiles)


def split_tiles(boards):
    return boards.reshape(-1, 3, 8, 32, 8, 32).permute(0, 2, 4, 1, 3, 5).reshape(-1, 3, 32, 32)


class BoardAdapter(nn.Module):
    def __init__(self, classifier):
        super().__init__()
        self.classifier = classifier

    def forward(self, board, base):
        scores = self.classifier(split_tiles(board)).reshape(-1, 64, OTHER_STYLE + 1)
        classes = scores.argmax(dim=-1)
        probability = scores.softmax(dim=-1)[..., 1:OTHER_STYLE].amax(dim=-1)
        familiar = (classes > 0) & (classes < OTHER_STYLE) & (probability > 0.94)
        unknown = classes == OTHER_STYLE
        # Require agreement across the board before using the specialized classifier.
        select = familiar.sum(dim=1, keepdim=True) >= 2 + 2 * unknown.sum(dim=1, keepdim=True)
        return torch.where((select & ~unknown).unsqueeze(-1), scores[..., :OTHER_STYLE], base)


class DarkBoardColors(nn.Module):
    """Use two well-separated brightness groups on recognized dark boards."""

    def __init__(self):
        super().__init__()
        self.register_buffer("top_half", (torch.arange(64) < 32).reshape(1, 64))
        mean = torch.tensor([0.485, 0.456, 0.406])
        std = torch.tensor([0.229, 0.224, 0.225])
        luma = torch.tensor([0.299, 0.587, 0.114])
        self.register_buffer("luma_weight", (std * luma).reshape(1, 3, 1, 1))
        self.register_buffer("luma_offset", (mean * luma).sum())

    def forward(self, board, scores, orientation, adapted):
        tiles = split_tiles(board)
        lightness = (tiles * self.luma_weight).sum(dim=1) + self.luma_offset
        # Ignore the square border and use the bright part of each figure.
        center = lightness[:, 5:27, 5:27].reshape(-1, 484)
        brightness = center.topk(96, sorted=False).values.amin(dim=1).reshape(-1, 64)
        dark_board = (lightness.reshape(-1, 64 * 32 * 32) < 0.44).float().mean(dim=1, keepdim=True) > 0.60
        classes = scores.argmax(dim=-1)
        occupied = (classes != 0) & adapted.squeeze(-1)
        low = torch.where(occupied, brightness, 1.0).amin(dim=1, keepdim=True)
        high = torch.where(occupied, brightness, 0.0).amax(dim=1, keepdim=True)
        white = occupied & (brightness > (low + high) / 2)
        black = occupied & ~white
        white_count = white.sum(dim=1, keepdim=True)
        black_count = black.sum(dim=1, keepdim=True)
        separation = torch.where(white, brightness, 1.0).amin(dim=1, keepdim=True)
        separation = separation - torch.where(black, brightness, 0.0).amax(dim=1, keepdim=True)
        valid = dark_board & (white_count >= 2) & (black_count >= 2) & (separation >= 0.13)

        # Preserve the recognized piece type while assigning its color.
        shape = torch.maximum(scores[..., 1:7], scores[..., 7:13])
        corrected = torch.cat(
            (scores[..., :1], shape - 20 * black.unsqueeze(-1), shape - 20 * white.unsqueeze(-1)),
            dim=-1,
        )
        mismatch = (white & (classes >= 7)) | (black & (classes < 7))
        scores = torch.where((valid & mismatch).unsqueeze(-1), corrected, scores)

        white_top = (white & self.top_half).sum(dim=1, keepdim=True)
        black_top = (black & self.top_half).sum(dim=1, keepdim=True)
        enough = valid & (white_count >= 5) & (black_count >= 5)
        black_bottom = enough & (5 * white_top >= 4 * white_count) & (5 * black_top <= black_count)
        white_bottom = enough & (5 * black_top >= 4 * black_count) & (5 * white_top <= white_count)
        flip = (black_bottom & (orientation[:, :1] > orientation[:, 1:])) | (
            white_bottom & (orientation[:, :1] < orientation[:, 1:])
        )
        return scores, torch.where(flip, orientation.flip(dims=(1,)), orientation)


def fit_tiles(sprites, references, device):
    positives = list(samples(sprites, 19, 1440, PALETTES))
    positives.extend(samples(sprites, 20, 720, DARK_PALETTES, dark_pieces=True))
    positives.extend(samples(sprites, 21, 320, DARK_PALETTES, dark_pieces=True, clipped=True))
    positives.extend(samples(sprites, 22, 560, PHOTO_PALETTES, camera=True))
    positives.extend(samples(sprites, 23, 560, DARK_PALETTES, dark_pieces=True, camera=True))
    negatives = [
        (image, [OTHER_STYLE if label else 0 for label in labels])
        for i, group in enumerate(references)
        for image, labels in samples(group, 66 + i, 320, PALETTES)
    ]
    negatives.extend(
        (image, [OTHER_STYLE if label else 0 for label in labels])
        for i, group in enumerate(references)
        for image, labels in samples(group, 80 + i, 96, DARK_PALETTES, dark_pieces=True)
    )
    negatives.extend(
        (image, [OTHER_STYLE if label else 0 for label in labels])
        for i, group in enumerate(references)
        for image, labels in samples(group, 84 + i, 120, PHOTO_PALETTES + DARK_PALETTES, camera=True)
    )
    examples = positives + negatives
    boards = torch.from_numpy(np.stack([np.asarray(image) for image, _ in examples]))
    # Keep the training images in byte form and normalize each batch on the device.
    tiles = split_tiles(boards.permute(0, 3, 1, 2)).to(device)
    targets = torch.tensor([label for _, labels in examples for label in labels], device=device)
    weight = torch.bincount(targets, minlength=OTHER_STYLE + 1).float().clamp_min(1).pow(-0.4)
    criterion = nn.CrossEntropyLoss(weight=weight)
    classifier = TileClassifier().to(device)
    optimizer = torch.optim.AdamW(classifier.parameters(), lr=0.002)
    epochs = 14
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=0.00015)
    mean = torch.tensor((0.485, 0.456, 0.406), device=device)[None, :, None, None]
    std = torch.tensor((0.229, 0.224, 0.225), device=device)[None, :, None, None]
    for epoch in range(epochs):
        correct = torch.zeros((), device=device)
        for batch in torch.randperm(len(targets), device=device).split(512):
            tensor = (tiles[batch].float() / 255.0 - mean) / std
            predicted = classifier(tensor)
            loss = criterion(predicted, targets[batch])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            correct += (predicted.argmax(dim=1) == targets[batch]).sum()
        schedule.step()
        if epoch in (0, 4, 9, epochs - 1):
            print(f"Epoch {epoch + 1}/{epochs}: training squares {correct.item() / len(targets):.2%}", flush=True)
    return BoardAdapter(classifier.cpu()).eval()


def append_module(model, module, example, inputs, outputs, prefix):
    opset = next(op.version for op in model.opset_import if not op.domain)
    buffer = BytesIO()
    torch.onnx.export(
        module,
        example,
        buffer,
        input_names=list(inputs),
        output_names=list(outputs),
        dynamic_axes={name: {0: "n"} for name in (*inputs, *outputs)},
        opset_version=opset,
        dynamo=False,
    )
    extension = compose.add_prefix(onnx.load_model_from_string(buffer.getvalue()), prefix)
    inputs = {prefix + name: value for name, value in inputs.items()}
    outputs = {prefix + name: value for name, value in outputs.items()}
    for node in extension.graph.node:
        for index, name in enumerate(node.input):
            if name in inputs:
                node.input[index] = inputs[name]
        for index, name in enumerate(node.output):
            if name in outputs:
                node.output[index] = outputs[name]
    model.graph.node.extend(extension.graph.node)
    model.graph.initializer.extend(extension.graph.initializer)


def export_adapter(model, adapter):
    base_output = next(node for node in model.graph.node if "squares" in node.output)
    base_output.output[0] = "base_square_logits"
    append_module(
        model, adapter, (torch.zeros(1, 3, 256, 256), torch.zeros(1, 64, OTHER_STYLE)),
        {"pixels": "board", "base": "base_square_logits"}, {"result": "squares"}, "duolingo/",
    )


def export_dark_colors(model):
    squares = next(node for node in model.graph.node if "squares" in node.output)
    orientation = next(node for node in model.graph.node if "orientation" in node.output)
    squares.output[0] = "uncalibrated_squares"
    orientation.output[0] = "uncalibrated_orientation"
    append_module(
        model, DarkBoardColors().eval(),
        (torch.zeros(1, 3, 256, 256), torch.zeros(1, 64, OTHER_STYLE),
         torch.zeros(1, 2), torch.zeros(1, 64, 1, dtype=torch.bool)),
        {"pixels": "board", "scores": "uncalibrated_squares",
         "direction": "uncalibrated_orientation", "adapted": squares.input[0]},
        {"result": "squares", "corrected_direction": "orientation"}, "duolingo_colors/",
    )
    onnx.checker.check_model(model)


def classify(session, examples):
    output = []
    for start in range(0, len(examples), 8):
        batch, _ = zip(*examples[start:start + 8])
        (scores,) = session.run(["squares"], {"board": np.stack([to_array(img) for img in batch])})
        output.extend(scores.argmax(axis=-1))
    return np.asarray(output)


def report(name, examples, base, candidate, *, teacher=False):
    before = classify(base, examples)
    after = classify(candidate, examples)
    labels = before if teacher else np.asarray([labels for _, labels in examples])
    counts = tuple(int((predicted == labels).all(axis=1).sum()) for predicted in (before, after))
    print(f"{name}: exact {counts[0]} -> {counts[1]}/{len(labels)}, "
          f"squares {(before == labels).mean():.3%} -> {(after == labels).mean():.3%}", flush=True)
    return counts


def open_session(model, providers):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 6
    options.log_severity_level = 3
    return ort.InferenceSession(str(model), options, providers=providers)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sprites", type=Path)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cuda", action="store_true")
    args = parser.parse_args()
    if args.base.resolve() == args.output.resolve():
        parser.error("--output must differ from --base")
    model = onnx.load(args.base)
    if any(tensor.name == "duolingo_head_weights" or tensor.name.startswith("duolingo/")
           for tensor in model.graph.initializer):
        parser.error("--base must point to the original, unadapted board.onnx")
    torch.manual_seed(19)
    torch.set_num_threads(6)
    if args.cuda and not torch.cuda.is_available():
        parser.error("--cuda requires CUDA in PyTorch")
    device = torch.device("cuda" if args.cuda else "cpu")
    sprites = load_sprites(args.sprites)
    references = (reference_sprites(), diagram_sprites())
    print(f"Training a square classifier on {device}", flush=True)
    adapter = fit_tiles(sprites, references, device)
    export_adapter(model, adapter)
    export_dark_colors(model)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as directory:
        staged = Path(directory) / "board.onnx"
        onnx.save(model, staged)
        providers = ["CUDAExecutionProvider"] if args.cuda else ["CPUExecutionProvider"]
        base, candidate = [open_session(path, providers) for path in (args.base, staged)]
        if any(session.get_providers()[0] != providers[0] for session in (base, candidate)):
            raise RuntimeError(f"Could not initialize {providers[0]}")
        test = list(samples(sprites, 871, 128, PALETTES))
        before, after = report("Duolingo held-out", test, base, candidate)
        reported = [
            report(f"Reported placement {i + 1}", list(samples(
                sprites, 44 + i, 32, PALETTES[:2], [CLASSES[index] for index in to_indices(placement)]
            )), base, candidate)
            for i, placement in enumerate((REPORTED_POSITION, BLACK_AT_BOTTOM))
        ]
        dark = list(samples(sprites, 872, 96, DARK_PALETTES, dark_pieces=True))
        dark_before, dark_after = report("Dark Duolingo held-out", dark, base, candidate)
        clipped = list(samples(sprites, 873, 64, DARK_PALETTES, dark_pieces=True, clipped=True))
        clipped_before, clipped_after = report("Dark Duolingo with clipped rank", clipped, base, candidate)
        knights = [CLASSES[index] for index in to_indices(KNIGHT_COLORS)]
        knight_cases = list(samples(sprites, 329, 32, DARK_PALETTES, knights, dark_pieces=True))
        knight_before, knight_after = report("Dark knights, re-rendered", knight_cases, base, candidate)
        captures = [
            example
            for i, placement in enumerate(USER_RENDERS)
            for example in samples(
                sprites, 682 + i, 48, DARK_PALETTES if i < 2 else PHOTO_PALETTES,
                [CLASSES[index] for index in to_indices(placement)], dark_pieces=i < 2, camera=True,
            )
        ]
        capture_before, capture_after = report("User positions with camera effects", captures, base, candidate)
        other_styles = [
            example for i, group in enumerate(references)
            for example in samples(group, 93 + i, 48, PALETTES[:4])
        ]
        style_before, style_after = report("Other synthetic styles", other_styles, base, candidate)
        locator = OnnxPredictorV2(
            args.base, args.base.with_name("locator.onnx"), providers=["CPUExecutionProvider"]
        )
        bundled = [Image.open(path).convert("RGB") for path in [
            ROOT / "web" / "compare.png", *sorted((ROOT / "images").glob("*.png"))
        ]]
        crops = [(board_input(img, quad), [0] * 64) for img, quad in zip(bundled, locator.locate(bundled))]
        expected, retained = report("Bundled boards, base model agreement", crops, base, candidate, teacher=True)
        if (
            after <= before
            or dark_after <= dark_before
            or clipped_after <= clipped_before
            or knight_after <= knight_before
            or capture_after <= capture_before
            or any(new < old for old, new in reported)
            or style_after < style_before
            or expected != retained
        ):
            raise RuntimeError("The candidate did not pass the recognition checks")
        del candidate
        staged.replace(args.output)
    print(f"Saved {args.output}", flush=True)


if __name__ == "__main__":
    main()
