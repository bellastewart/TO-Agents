import os
import shutil
import nbformat
from nbconvert import HTMLExporter
import inspect
import re
import subprocess


def export_notebook_function_and_move_folder(
    notebook_path: str,
    search_snippet: str,
    func,
    initial_problem: str,
    cap=None,
    out_dir: str = "Experiments_Nov6",
    base_name: str = None,
):
    """
    Automatically finds ALL folders matching screenshots_revision_X
    and renames them to <base_name>_revision_X.
    
    Folder hierarchy produced:

    out_dir/
        initial_problem/
            original_TO_JSON/
            <base_name>/
                <base_name>.html
                <base_name>.txt
                <base_name>_revision_1/
                <base_name>_revision_2/
                ...
                <base_name>_revised_JSON/
                <base_name>_objective_history/
    """

    # -----------------------------------------
    # 1. Prompt user for base name
    # -----------------------------------------

    if base_name is None:
        base_name = input("Enter base name: ").strip()
    if not base_name:
        raise ValueError("Base name cannot be empty.")

    notebook_out = f"{base_name}.html"
    func_out = f"{base_name}.txt"

    # -----------------------------------------
    # 2. Create out_dir/initial_problem directory
    # -----------------------------------------
    problem_dir = os.path.join(out_dir, initial_problem)   # ← renamed
    os.makedirs(problem_dir, exist_ok=True)

    # -----------------------------------------
    # 2b. Save EXACT captured cell output (.txt)
    # -----------------------------------------
    if cap is not None:
        cell_output_name = f"{base_name}_checkpoint_output.txt"
        cell_output_path = os.path.join(problem_dir, cell_output_name)
        
        with open(cell_output_path, "w", encoding="utf-8") as f:
            f.write(cap.stdout)
            f.write(cap.stderr)
        
        print(f"Saved checkpoint cell output → {cell_output_path}")
    else:
        cell_output_name = None
        cell_output_path = None
        print("⏭️ No captured output (cap=None) — skipped")


    # -----------------------------------------
    # 3. Export filtered notebook cells
    # -----------------------------------------
    nb = nbformat.read(notebook_path, as_version=4)
    matched = [
        cell for cell in nb.cells
        if cell.cell_type == "code" and search_snippet in cell.source
    ]
    if not matched:
        raise ValueError(f"No cell found containing: {search_snippet}")

    nb.cells = matched

    exporter = HTMLExporter(template_name="lab")
    body, _ = exporter.from_notebook_node(nb)

    html_path = os.path.join(problem_dir, notebook_out)
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(body)

    print(f"Saved filtered notebook cells → {html_path}")

    # -----------------------------------------
    # 4. Export function source
    # -----------------------------------------
    func_code = inspect.getsource(func)
    func_path = os.path.join(problem_dir, func_out)

    with open(func_path, "w", encoding="utf-8") as f:
        f.write(func_code)

    print(f"Saved function definition → {func_path}")

    # -----------------------------------------
    # 5. Create final container: out_dir/initial_problem/base_name/
    # -----------------------------------------
    final_container = os.path.join(problem_dir, base_name)
    os.makedirs(final_container, exist_ok=True)

    shutil.move(html_path, os.path.join(final_container, notebook_out))
    shutil.move(func_path, os.path.join(final_container, func_out))
    if cell_output_path and os.path.exists(cell_output_path):
        shutil.move(cell_output_path, os.path.join(final_container, cell_output_name))


    print(f"Moved primary outputs to → {final_container}")

    # # -----------------------------------------
    # # 5b. Convert full notebook to HTML and move
    # # -----------------------------------------
    # full_html_name = f"{base_name}_FULL.html"
    # subprocess.run(
    #     [
    #         "python", "-m", "nbconvert", "--to", "html",
    #         notebook_path,
    #         "--output", full_html_name,
    #         "--output-dir", final_container,
    #     ],
    #     check=True,
    # )
    # print(f"Saved full notebook HTML → {os.path.join(final_container, full_html_name)}")


    # -----------------------------------------
    # 5c. Move run output log if it exists
    # -----------------------------------------
    run_output_log = f"{base_name}_run_output.txt"
    if os.path.exists(run_output_log):
        shutil.move(run_output_log, os.path.join(final_container, run_output_log))
        print(f"Saved run output log → {os.path.join(final_container, run_output_log)}")

    # -----------------------------------------
    # 6. Find ALL screenshots_revision_X folders
    # -----------------------------------------
    revision_folders = [
        d for d in os.listdir(".")
        if re.match(r"screenshots_revision_\d+$", d)
    ]
    print(f"🔍 Found revision folders: {revision_folders}")

    for folder in revision_folders:
        match = re.match(r"screenshots_revision_(\d+)$", folder)
        X = match.group(1)
        new_name = f"{base_name}_revision_{X}"
        dest = os.path.join(final_container, new_name)
        print(f"Renaming {folder} → {new_name}")
        shutil.move(folder, dest)


    # -----------------------------------------
    # 6b. Find ALL to_state_revision_X folders
    # -----------------------------------------
    to_state_folders = [
        d for d in os.listdir(".")
        if re.match(r"to_state_revision_\d+$", d)
    ]
    print(f"🔍 Found to_state revision folders: {to_state_folders}")

    for folder in to_state_folders:
        match = re.match(r"to_state_revision_(\d+)$", folder)
        X = match.group(1)
        new_name = f"{base_name}_to_state_revision_{X}"
        dest = os.path.join(final_container, new_name)
        print(f"Renaming {folder} → {new_name}")
        shutil.move(folder, dest)

    # -----------------------------------------
    # 6c. Find ALL manufacture_revision_X folders
    # -----------------------------------------
    manufacture_folders = [
        d for d in os.listdir(".")
        if re.match(r"manufacture_revision_\d+$", d)
    ]
    print(f"🔍 Found manufacture revision folders: {manufacture_folders}")

    for folder in manufacture_folders:
        match = re.match(r"manufacture_revision_(\d+)$", folder)
        X = match.group(1)
        new_name = f"{base_name}_manufacture_revision_{X}"
        dest = os.path.join(final_container, new_name)
        print(f"Renaming {folder} → {new_name}")
        shutil.move(folder, dest)


    
    # -----------------------------------------
    # 7. Move & rename JSON folders
    # -----------------------------------------
    rename_map = {
        "revised_TO_JSON": f"{base_name}_revised_JSON",
        "objective_history": f"{base_name}_objective_history"
    }

    for src, renamed in rename_map.items():
        if os.path.exists(src):
            dest = os.path.join(final_container, renamed)
            shutil.move(src, dest)
            print(f"Added JSON data folder: {dest}")
        else:
            print(f"Skipped missing folder: {src}")

    # -----------------------------------------
    # 8. Move original_TO_JSON next to base_name folder
    # -----------------------------------------
    #6c skip original if it exists
    original_folder = "original_TO_JSON"
    if os.path.exists(original_folder):
        dest = os.path.join(problem_dir, original_folder)
        if os.path.exists(dest):
            print(f"⏭️ original_TO_JSON already exists at {dest} — skipped")
        else:
            shutil.move(original_folder, dest)
            print(f"📁 Added original_TO_JSON → {dest}")
    else:
        print("original_TO_JSON missing — skipped")

    print(f"Final structure ready at → {problem_dir}")
    return problem_dir



