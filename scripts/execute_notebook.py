from pathlib import Path
import nbformat
from nbclient import NotebookClient

if __name__ == "__main__":
    project = Path(__file__).resolve().parents[1]
    path = project / "notebooks/01_local_train_4h.ipynb"
    notebook = nbformat.read(path, as_version=4)
    client = NotebookClient(notebook, timeout=180, kernel_name="cvfootball-gpt",
                            resources={"metadata": {"path": str(project.parent)}})
    def save_cell(**kwargs):
        nbformat.write(notebook, path)
    client.on_cell_complete = save_cell
    try:
        client.execute()
    finally:
        nbformat.write(notebook, path)
    print(f"Executed {path}; background experiment remains independent of notebook kernel")
