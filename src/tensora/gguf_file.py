import numpy as np
from gguf import GGUFReader, ReaderTensor
from gguf.quants import dequantize


# Note 1: A GGUF file contains metadata describing the model and tensors holding its learned weights.
class GgufFile:
    def __init__(self, path: str):
        # Note 2: The reader maps the file into memory so we can inspect shapes before decoding weights.
        self.reader = GGUFReader(path)
        # Note 3: Index tensors once by name so each layer can look up its weights directly.
        self.tensors = {tensor.name: tensor for tensor in self.reader.tensors}

    # Note 4: Read text metadata such as the architecture name "qwen3".
    def get_string(self, key: str) -> str:
        return str(self.reader.fields[key].contents())

    # Note 5: Counts and dimensions must be nonnegative. Python integers can also hold negative values.
    def get_unsigned(self, key: str) -> int:
        value = int(self.reader.fields[key].contents())
        if value < 0:
            raise ValueError(f"Expected unsigned value for {key}")
        return value

    # Note 6: Settings such as RMSNorm epsilon need fractional values.
    def get_float(self, key: str) -> float:
        return float(self.reader.fields[key].contents())

    # Note 7: Use this for optional weights. A missing output.weight can mean the model shares weights.
    def find_tensor(self, name: str) -> ReaderTensor | None:
        return self.tensors.get(name)

    # Note 8: Use this when the model cannot load without the tensor. Name it in the error.
    def require_tensor(self, name: str) -> ReaderTensor:
        tensor = self.find_tensor(name)
        if tensor is None:
            raise ValueError(f"Missing tensor: {name}")
        return tensor

    # Note 9: ReaderTensor describes the stored data. This method returns the numerical array.
    def load_weights(self, name: str) -> np.ndarray:
        tensor = self.require_tensor(name)
        # Note 10: The tensor type tells dequantize how to decode the bytes. Q8_0 uses a scale per block.
        return dequantize(tensor.data, tensor.tensor_type)
