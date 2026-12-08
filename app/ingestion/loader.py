from pathlib import Path
# imports @dataclass decorator which automatically generates boiler plate methods for classes designed primarily to store data.
from dataclasses import dataclass


@dataclass
class LoadedDocument:
    text: str
    metadata: dict


def load_document(file_path: str | Path) -> LoadedDocument:

    path = Path(file_path)

    # checking if the path exists
    if not path.is_file():
        raise FileNotFoundError(f"The file {file_path} does not exist.")

    # checking whether the file format is supported
    if path.suffix.lower() not in [".txt", ".md"]:
        raise ValueError(
            f"Unsupported file format: {path.suffix}. Supported formats are .txt and .md.")

    # extractig the text from the file
    text = path.read_text(encoding="utf-8")

    # collecting the metadata
    metadata = {
        "source": str(path),
        "file_type": path.suffix.lower().lstrip("."),
    }

    return LoadedDocument(
        text=text,
        metadata=metadata
    )
