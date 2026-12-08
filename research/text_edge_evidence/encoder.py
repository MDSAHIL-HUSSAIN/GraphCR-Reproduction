"""Run one pinned MiniLM checkpoint locally in an isolated CPU runtime."""
import argparse
from hashlib import sha1, sha256
from importlib.metadata import version
import json
from pathlib import Path
from urllib.request import urlopen


def model_files(config, directory):
    directory.mkdir(parents=True, exist_ok=True)

    def fetch(relative, validate):
        path = directory / Path(relative).name
        if not path.exists():
            remote = f"https://huggingface.co/{config['model']}/resolve/{config['revision']}/{relative}"
            with urlopen(remote, timeout=90) as source:
                body = source.read()
            if not validate(body):
                raise ValueError(f"Downloaded checksum differs for {relative}")
            temporary = path.with_suffix(".partial")
            temporary.write_bytes(body)
            temporary.replace(path)
        if not validate(path.read_bytes()):
            raise ValueError(f"Cached checksum differs for {relative}")
        return path

    tokenizer = fetch("tokenizer.json", lambda b: sha1(f"blob {len(b)}\0".encode() + b).hexdigest()
                      == config["tokenizer_git_blob"])
    weights = fetch(config["weights"], lambda b: sha256(b).hexdigest() == config["weights_sha256"])
    return tokenizer, weights


def encode(config, directory, texts, threads):
    for dependency, expected in config["runtime"].items():
        if version(dependency) != expected:
            raise ValueError(f"Unexpected encoder dependency version: {dependency}")
    import numpy as np
    import onnxruntime as ort
    from tokenizers import Tokenizer
    tokenizer_path, weights = model_files(config, directory)
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    tokenizer.enable_truncation(max_length=config["max_tokens"])
    tokenizer.enable_padding(pad_id=tokenizer.token_to_id("[PAD]"))
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(weights), sess_options=options, providers=["CPUExecutionProvider"])
    inputs = {value.name for value in session.get_inputs()}
    result = np.zeros((len(texts), config["embedding_size"]), dtype=np.float32)
    # Group comparable serialized lengths to reduce padding, with stable tie-breaking.
    nonempty = sorted((i for i, s in enumerate(texts) if s), key=lambda i: (len(texts[i]), i))
    for start in range(0, len(nonempty), config["batch"]):
        ids = nonempty[start:start+config["batch"]]
        batch = tokenizer.encode_batch([texts[i] for i in ids])
        arrays = {"input_ids": np.asarray([row.ids for row in batch], dtype=np.int64),
                  "attention_mask": np.asarray([row.attention_mask for row in batch], dtype=np.int64),
                  "token_type_ids": np.asarray([row.type_ids for row in batch], dtype=np.int64)}
        token_values, = session.run(["last_hidden_state"], {key: arrays[key] for key in inputs})
        mask = arrays["attention_mask"].astype(np.float32)[..., None]
        pooled = (token_values*mask).sum(axis=1) / mask.sum(axis=1)
        result[ids] = pooled/np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12)
    if not np.isfinite(result).all():
        raise ValueError("Encoder emitted non-finite embeddings")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", type=Path, required=True)
    p.add_argument("--texts", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()
    protocol = json.loads(Path(__file__).with_name("protocol.json").read_text(encoding="utf-8"))
    if args.texts is None:
        model_files(protocol, args.models)
    else:
        if args.out is None or args.threads < 1:
            p.error("Encoding requires an output file and positive thread count")
        import numpy as np
        texts = json.loads(args.texts.read_text(encoding="utf-8"))
        np.save(args.out, encode(protocol, args.models, texts, args.threads), allow_pickle=False)
