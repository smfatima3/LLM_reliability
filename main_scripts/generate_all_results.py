"""Compatibility entry point for the shared, event-based evaluation."""
if __package__:
    from .evaluation import main
else:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from main_scripts.evaluation import main

if __name__ == "__main__":
    main()
