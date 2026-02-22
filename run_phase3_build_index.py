from src.utils.io import read_yaml
from src.rag.index_build import build_index

def main():
    cfg = read_yaml("configs/phase3_rag.yaml")
    build_index(cfg)
    print("Phase 3 index built successfully.")

if __name__ == "__main__":
    main()
