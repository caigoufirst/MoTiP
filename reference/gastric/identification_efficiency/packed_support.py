from common import *
from dataclasses import dataclass
PX=224
UM=.5
@dataclass
class PackedSupport:
    directory: Path
    metadata: dict
    packed: np.ndarray

    @classmethod
    def open(cls, directory: str | Path) -> "PackedSupport":
        directory = Path(directory)
        metadata = read(directory / "support_raster.json")
        packed = np.load(track(directory / "effective_core_support_global_0p5um.packbits.npy"),
                         mmap_mode="r", allow_pickle=False)
        if metadata.get("bitorder", "little") != "little":
            raise ValueError("registered little-endian support bits required")
        if tuple(metadata["pixel_size_um"]) != (UM, UM):
            raise ValueError("registered 0.5 um support required")
        h, w = map(int, metadata["unpacked_shape"])
        if h % PX or w % PX or packed.shape != (h, (w + 7) // 8):
            raise ValueError("support shape is inconsistent with 224-pixel patches")
        return cls(directory, metadata, packed)

    @property
    def shape(self) -> tuple[int, int]:
        return tuple(map(int, self.metadata["unpacked_shape"]))

    @property
    def origin(self) -> tuple[float, float]:
        return tuple(map(float, self.metadata["origin_um"]))

    def read(self, y0: int, y1: int, x0: int, x1: int) -> np.ndarray:
        """Exact rectangular bit extraction; out-of-bounds squares are invalid."""
        if y1 < y0 or x1 < x0:
            raise ValueError("negative rectangle")
        result = np.zeros((y1 - y0, x1 - x0), dtype=bool)
        h, w = self.shape
        ya, yb, xa, xb = max(0, y0), min(h, y1), max(0, x0), min(w, x1)
        if yb > ya and xb > xa:
            ba, bb = xa // 8, (xb + 7) // 8
            bits = np.unpackbits(self.packed[ya:yb, ba:bb], axis=1, bitorder="little")
            result[ya-y0:yb-y0, xa-x0:xb-x0] = bits[:, xa-8*ba:xb-8*ba]
        return result

    def patch(self, row: int, column: int) -> np.ndarray:
        return self.read(row*PX, (row+1)*PX, column*PX, (column+1)*PX)


