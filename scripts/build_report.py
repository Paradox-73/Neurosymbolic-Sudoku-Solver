"""Build the project report: compile report/report.tex to report/report.pdf."""
import os
import subprocess

HERE = os.path.join(os.path.dirname(__file__), "..", "report")

for _ in range(2):  # second pass resolves table of contents / cross-references
    subprocess.run(["xelatex", "-interaction=nonstopmode", "report.tex"],
                   cwd=HERE, check=True, capture_output=True)
print("wrote report/report.pdf")
