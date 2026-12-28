from pathlib import Path
from src.data_validation import ChunkRecord
from tqdm import tqdm
import os


class Chunker:
    def __init__(self, max_chunk_size: int = 1500) -> None:
        self.size = max_chunk_size
        self.all_chunks: list[ChunkRecord] = []

    def _add_chunk(self, file_path: str, start: int, end: int,
                   content: str) -> None:
        clean_content = content.strip()
        if not clean_content:
            return

        self.all_chunks.append(
            ChunkRecord(
                file_path=file_path,
                first_character_index=start,
                last_character_index=end,
                content=content,
            )
        )

    def chunk_doc_files(self, content: str, file_path: str) -> None:
        """Fixed line-snapping window for .md / .txt files."""
        total = len(content)
        pos = 0

        while pos < total:
            if total - pos <= self.size:
                self._add_chunk(file_path, pos, total, content[pos:total])
                break

            hard_end = pos + self.size
            newline_idx = content.rfind(
                "\n", pos + (self.size // 2), hard_end)
            end = newline_idx + 1 if newline_idx > pos else hard_end

            self._add_chunk(file_path, pos, end, content[pos:end])
            pos = end

    def chunk_code_files(self, content: str, file_path: str) -> None:
        lines = content.splitlines(keepends=True)
        if not lines:
            return

        current_chunk = ""
        chunk_start = 0
        offset = 0

        for line in lines:
            is_def_or_class = line.startswith(
                ("class ", "def ", "async def ")
            )
            too_big = len(current_chunk) + len(line) > self.size

            if current_chunk and (is_def_or_class or too_big):
                self._add_chunk(file_path, chunk_start, offset, current_chunk)
                current_chunk = ""
                chunk_start = offset

            current_chunk += line
            offset += len(line)

        if current_chunk.strip():
            self._add_chunk(file_path, chunk_start, offset, current_chunk)

    def process_document(self, target_dir: str) -> None:
        if self.size > 2000:
            raise ValueError("max_chunk_size exeeded the limit of 2000")
        t_path = Path(target_dir)
        if not t_path.exists():
            print(f"Warning: Target path {target_dir} does not exist.")
            return

        files = [t_path] if t_path.is_file() else sorted(t_path.rglob("*"))
        for file_path in tqdm(files, desc="Serialization in progress"):
            if not file_path.is_file():
                continue

            suffix = file_path.suffix.lower()
            if suffix not in {".py", ".md", ".txt"}:
                continue

            try:
                if not os.access(file_path, os.R_OK):
                    raise Exception()

                content = file_path.read_text(encoding="utf-8")
            except Exception as e:
                print(f"Error reading {file_path}: {e}")
                continue

            rel_path = str(file_path)
            if suffix in {".md", ".txt"}:
                self.chunk_doc_files(content, rel_path)
            elif suffix == ".py":
                self.chunk_code_files(content, rel_path)
