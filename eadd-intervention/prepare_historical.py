"""Extract the two published historical result tables, verifying exact identities."""
from pathlib import Path
import hashlib, zipfile, argparse
HERE=Path(__file__).resolve().parent
ARCHIVE_SHA="b8e53b5c4ed5f23b089fa88ebe7f98dda0f2984ec35e8642a98a78a7e696b0e5"
FILES={
    "combined.csv":"b4375784211787341e7b31c7575351ccc928b9dcc78cbd879e8df0f2043e12a2",
    "stage_details.csv":"3a6bddf59d4427c41db938e75d0e6714bf75deaa5c5212f67dfcd4bb903b5252",
}
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--archive",type=Path,default=HERE.parent/"edar-v13/verification/ISDFS_2027_EADD_Verification_Archive.zip")
    p.add_argument("--out",type=Path,default=HERE/"historical")
    a=p.parse_args()
    assert hashlib.sha256(a.archive.read_bytes()).hexdigest()==ARCHIVE_SHA, "Archive SHA-256 mismatch"
    a.out.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(a.archive) as z:
        for name,sha in FILES.items():
            data=z.read("sources/"+name)
            assert hashlib.sha256(data).hexdigest()==sha,name
            dst=a.out/name
            if dst.exists():
                assert dst.read_bytes()==data,f"Existing file differs: {dst}"
            else: dst.write_bytes(data)
    print("Historical result tables verified and ready.")
if __name__=="__main__":main()
