"""공개 금융 이상거래 데이터셋(PaySim, ULB Credit Card Fraud) 수집 및 Parquet 변환기.

실행 예시:
    python -m ml.data.download
    python -m ml.data.download --force --keep-raw

왜 Parquet(snappy) + 저용량 dtype으로 변환하나요?
- 원본 PaySim CSV(약 493MB, 636만 행)를 매번 CSV로 읽으면 로딩이 느리고 RAM 사용량이 큽니다.
- 금액·시간·라벨을 float32/int32/int8로 다운캐스팅해 Parquet으로 저장하면
  용량과 로딩 시간이 크게 줄어들고, 이후 EDA·피처 생성·모델 학습을 재현성 있게 반복할 수 있습니다.
"""

from __future__ import annotations

import argparse
import shutil
import urllib.request
from pathlib import Path

import pandas as pd

# 저장소 루트 기준 원본 데이터 저장 경로 (.gitignore로 추적 제외됨)
REPO_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_DIR = REPO_ROOT / "data" / "raw"

# 1차 후보: PaySim (계좌 간 송금·현금인출·잔액 변화를 포함한 약 636만 건 데이터)
PAYSIM_CSV_URL = "https://huggingface.co/datasets/theman10/paysim/resolve/main/paysim.csv"
PAYSIM_FALLBACK_PARQUET_URLS = [
    "https://huggingface.co/datasets/flwrlabs/fed-fraud-paysim-banks/resolve/main/data/train-00000-of-00002.parquet",
    "https://huggingface.co/datasets/flwrlabs/fed-fraud-paysim-banks/resolve/main/data/train-00001-of-00002.parquet",
    "https://huggingface.co/datasets/flwrlabs/fed-fraud-paysim-banks/resolve/main/data/test-00000-of-00001.parquet",
]

# 2차 후보: ULB Credit Card Fraud (OpenML 1597, 실제 유럽 카드 거래 284,807건)
ULB_ARFF_URL = "https://www.openml.org/data/v1/download/1673544/creditcard.arff"

PAYSIM_PARQUET_PATH = RAW_DATA_DIR / "paysim.parquet"
ULB_PARQUET_PATH = RAW_DATA_DIR / "ulb_creditcard.parquet"

# 636만 행 메모리 폭증을 막기 위한 명시적 저용량 dtype 스키마
PAYSIM_DTYPES = {
    "step": "int32",
    "type": "string",
    "amount": "float32",
    "nameOrig": "string",
    "oldbalanceOrg": "float32",
    "newbalanceOrig": "float32",
    "nameDest": "string",
    "oldbalanceDest": "float32",
    "newbalanceDest": "float32",
    "isFraud": "int8",
    "isFlaggedFraud": "int8",
}


def _stream_download(url: str, dest: Path, chunk_size: int = 1024 * 1024) -> None:
    """대용량 파일을 메모리 적재 없이 스트리밍 방식으로 디스크에 저장합니다."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "finguard-ledger-downloader/1.0"})
    tmp_path = dest.with_suffix(dest.suffix + ".part")

    print(f"[다운로드 시작] {url}")
    with urllib.request.urlopen(req, timeout=180) as resp:
        total_str = resp.headers.get("Content-Length")
        total_bytes = int(total_str) if total_str and total_str.isdigit() else 0
        downloaded = 0
        last_reported_mb = 0

        with tmp_path.open("wb") as out:
            while True:
                chunk = resp.read(chunk_size)
                if not chunk:
                    break
                out.write(chunk)
                downloaded += len(chunk)
                current_mb = downloaded // (1024 * 1024)
                # 로그가 과도하게 쌓이지 않도록 약 50MB 간격으로 진행률을 출력합니다.
                if current_mb - last_reported_mb >= 50:
                    last_reported_mb = current_mb
                    if total_bytes > 0:
                        pct = downloaded * 100.0 / total_bytes
                        print(f"  - 진행률: {current_mb}MB / {total_bytes // (1024 * 1024)}MB ({pct:.1f}%)")
                    else:
                        print(f"  - 진행률: {current_mb}MB")

    # 다운로드가 완전히 끝난 뒤에만 최종 파일명으로 교체해 깨진 파일이 남지 않게 합니다.
    shutil.move(str(tmp_path), str(dest))
    print(f"[다운로드 완료] {dest} ({dest.stat().st_size / (1024 * 1024):.1f} MB)")


def _convert_paysim_csv_to_parquet(csv_path: Path, parquet_path: Path) -> int:
    """PaySim CSV를 컴팩트 dtype으로 읽어 snappy 압축 Parquet으로 변환합니다."""
    print("[변환] PaySim CSV -> Parquet 변환 중...")
    df = pd.read_csv(csv_path, dtype=PAYSIM_DTYPES)
    # 거래 유형은 5개 값뿐이므로 category로 저장해 용량과 필터링 속도를 함께 개선합니다.
    df["type"] = df["type"].astype("category")
    df.to_parquet(parquet_path, engine="pyarrow", compression="snappy", index=False)
    row_count = len(df)
    print(
        f"[완료] PaySim Parquet 저장: {parquet_path} "
        f"({row_count:,}행, {parquet_path.stat().st_size / (1024 * 1024):.1f} MB)"
    )
    return row_count


def _download_paysim_fallback(parquet_path: Path) -> int:
    """기본 CSV 미러 장애 시 HuggingFace Parquet 분할 파일 3개를 병합해 대체 적재합니다."""
    print("[대체 다운로드] flwrlabs/fed-fraud-paysim-banks 분할 Parquet 수집 중...")
    frames: list[pd.DataFrame] = []
    temp_files: list[Path] = []
    try:
        for idx, url in enumerate(PAYSIM_FALLBACK_PARQUET_URLS):
            shard_path = RAW_DATA_DIR / f"paysim_shard_{idx}.parquet"
            temp_files.append(shard_path)
            _stream_download(url, shard_path)
            frames.append(pd.read_parquet(shard_path))

        df = pd.concat(frames, ignore_index=True)
        for col, dtype in PAYSIM_DTYPES.items():
            if col in df.columns:
                df[col] = df[col].astype("category" if col == "type" else dtype)
        df.to_parquet(parquet_path, engine="pyarrow", compression="snappy", index=False)
        row_count = len(df)
        print(f"[완료] 대체 PaySim 병합 저장: {row_count:,}행")
        return row_count
    finally:
        for tmp in temp_files:
            if tmp.exists():
                tmp.unlink()


def download_paysim(*, force: bool = False, keep_raw: bool = False) -> Path:
    """PaySim 데이터셋을 확보하고 Parquet 파일 경로를 반환합니다."""
    if PAYSIM_PARQUET_PATH.exists() and not force:
        row_count = len(pd.read_parquet(PAYSIM_PARQUET_PATH, columns=["step"]))
        print(f"[건너뜀] 이미 존재합니다: {PAYSIM_PARQUET_PATH} ({row_count:,}행)")
        return PAYSIM_PARQUET_PATH

    csv_path = RAW_DATA_DIR / "paysim.csv"
    try:
        if not csv_path.exists() or force:
            _stream_download(PAYSIM_CSV_URL, csv_path)
        _convert_paysim_csv_to_parquet(csv_path, PAYSIM_PARQUET_PATH)
        if not keep_raw and csv_path.exists():
            csv_path.unlink()
            print(f"[정리] 원본 CSV 삭제 완료 (Parquet 보관): {csv_path}")
    except Exception as exc:
        print(f"[경고] 기본 PaySim CSV 다운로드/변환 실패: {exc}")
        if csv_path.exists():
            csv_path.unlink()
        _download_paysim_fallback(PAYSIM_PARQUET_PATH)

    return PAYSIM_PARQUET_PATH


def _parse_arff_header(arff_path: Path) -> tuple[list[str], int]:
    """ARFF 헤더에서 @attribute 컬럼명 목록과 @data 시작 줄 번호를 추출합니다."""
    columns: list[str] = []
    data_start_line = -1

    with arff_path.open("r", encoding="utf-8", errors="ignore") as f:
        for line_idx, raw_line in enumerate(f):
            stripped = raw_line.strip()
            if not stripped or stripped.startswith("%"):
                continue
            lower = stripped.lower()
            if lower.startswith("@attribute"):
                # 형식 예: @attribute 'V1' numeric  또는  @attribute Class {'0','1'}
                tokens = stripped.split(None, 2)
                if len(tokens) >= 2:
                    col_name = tokens[1].strip("'\"")
                    columns.append(col_name)
            elif lower == "@data":
                data_start_line = line_idx + 1
                break

    if not columns or data_start_line < 0:
        raise ValueError(f"ARFF 헤더 파싱에 실패했습니다: {arff_path}")
    return columns, data_start_line


def _convert_ulb_arff_to_parquet(arff_path: Path, parquet_path: Path) -> int:
    """OpenML ULB 신용카드 사기 ARFF 파일을 정제해 Parquet으로 저장합니다."""
    print("[변환] ULB Credit Card ARFF -> Parquet 변환 중...")
    columns, data_start_line = _parse_arff_header(arff_path)
    df = pd.read_csv(
        arff_path,
        skiprows=data_start_line,
        header=None,
        names=columns,
        na_values=["?"],
    )

    # OpenML ARFF의 Class 값은 '0'/'1' 문자열이나 따옴표가 섞여 올 수 있어 정수로 정규화합니다.
    df["Class"] = df["Class"].astype(str).str.strip("'\"").astype("int8")

    # 수치형 컬럼은 모두 float32로 통일해 메모리 효율과 학습 속도를 높입니다.
    for col in df.columns:
        if col != "Class":
            df[col] = pd.to_numeric(df[col], errors="raise").astype("float32")

    df.to_parquet(parquet_path, engine="pyarrow", compression="snappy", index=False)
    row_count = len(df)
    print(
        f"[완료] ULB Parquet 저장: {parquet_path} "
        f"({row_count:,}행, {parquet_path.stat().st_size / (1024 * 1024):.1f} MB)"
    )
    return row_count


def download_ulb(*, force: bool = False, keep_raw: bool = False) -> Path:
    """ULB Credit Card Fraud 데이터셋을 확보하고 Parquet 파일 경로를 반환합니다."""
    if ULB_PARQUET_PATH.exists() and not force:
        row_count = len(pd.read_parquet(ULB_PARQUET_PATH, columns=["Class"]))
        print(f"[건너뜀] 이미 존재합니다: {ULB_PARQUET_PATH} ({row_count:,}행)")
        return ULB_PARQUET_PATH

    arff_path = RAW_DATA_DIR / "creditcard.arff"
    if not arff_path.exists() or force:
        _stream_download(ULB_ARFF_URL, arff_path)
    _convert_ulb_arff_to_parquet(arff_path, ULB_PARQUET_PATH)
    if not keep_raw and arff_path.exists():
        arff_path.unlink()
        print(f"[정리] 원본 ARFF 삭제 완료 (Parquet 보관): {arff_path}")
    return ULB_PARQUET_PATH


def main() -> None:
    parser = argparse.ArgumentParser(description="공개 금융 이상거래 데이터셋(PaySim, ULB) 다운로드 및 변환")
    parser.add_argument("--force", action="store_true", help="기존 Parquet 파일이 있어도 다시 다운로드")
    parser.add_argument("--keep-raw", action="store_true", help="변환 후 원본 CSV/ARFF 파일을 삭제하지 않고 유지")
    args = parser.parse_args()

    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    download_paysim(force=args.force, keep_raw=args.keep_raw)
    download_ulb(force=args.force, keep_raw=args.keep_raw)
    print("[전체 완료] Phase 1 공개 데이터셋 준비가 끝났습니다.")


if __name__ == "__main__":
    main()
