"""Optional five-example smoke test on a local LRS3 parquet shard."""
import json
import sys
import numpy as np
import onnxruntime as ort
import pyarrow.parquet as pq

import model
from lipread import decode


def evaluate(path):
    model.check()
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    session = ort.InferenceSession(str(model.ROOT / "lipread_ctc.int8.onnx"), opts,
                                   providers=["CPUExecutionProvider"])
    tokens = json.loads((model.ROOT / "tokens.json").read_text(encoding="utf-8"))
    batch = next(pq.ParquetFile(path).iter_batches(batch_size=5, columns=["video", "label"]))
    for row in batch.to_pylist():
        x = np.array(row["video"], dtype=np.float32)
        if x.shape[1:] != (96, 96):
            raise ValueError("Expected grayscale 96 × 96 mouth crops.")
        x = (x[:, 4:92, 4:92] / 255 - .421) / .165
        scores = session.run(["log_probs"], {"video": x[None, None]})[0]
        print("Reference  ", row["label"].strip().upper())
        print("Estimate   ", decode(scores.argmax(-1).ravel(), tokens))


if __name__ == "__main__":
    evaluate(sys.argv[1])
