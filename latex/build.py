"""Build the VeriClaim deck with the upstream Beamer preamble and native slides."""

import re
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
fields = {
    "PresentationTitle": "VeriClaim",
    "PresentationShortTitle": "VeriClaim",
    "PresentationSubtitle": "An evidence trail for every claim decision",
    "PresenterNames": "HANFAOUI Karim \\and KAFIF Imane",
    "AcademicSupervisor": "",
    "PresenterEmail": "",
    "Programme": "HackShield Graduate Hackathon",
    "AcademicYear": "2026",
    "PresentationDate": "2026",
    "PresentationLocation": "HackShield Data \\& AI Challenge",
    "PartnerName": "AXA Global Business Services",
    "PartnerDepartment": "",
    "PartnerSupervisor": "",
}
preamble = (HERE / "presentation_template.tex").read_text(encoding="utf-8").split(r"\begin{document}", 1)[0]
for key, value in fields.items():
    preamble = re.sub(rf"\\newcommand{{\\{key}}}{{[^\n]*}}", lambda _: rf"\newcommand{{\{key}}}{{{value}}}",
                      preamble, count=1)
preamble = preamble.replace(r"\haspartnerfalse" + "\n", r"\haspartnertrue" + "\n", 1)
preamble += (r"""
\usepackage{booktabs}
\usepackage{xurl}
\usepackage{pgfplots}
\pgfplotsset{compat=1.18}
\definecolor{VCNavy}{HTML}{103A59}
\definecolor{VCTeal}{HTML}{17766E}
\definecolor{VCPale}{HTML}{EAF4F4}
\definecolor{VCMuted}{HTML}{536B7C}
\institute[EMSI]{\inst{1}HackShield Graduate Hackathon 2026\\Data \& AI Challenge\\Team \texttt{teamctb}}
\date[2026]{2026}
\newcommand{\GitHubURL}{https://github.com/carteeeltheboss/HackShield-Graduate-Hackathon-2026-Data-AI-Challenge/tree/teamctb}
\newcommand{\HuggingFaceURL}{https://huggingface.co/carteeeltheboss/HackShield-Graduate-Hackathon-2026-Data-AI-Challenge}
\begin{document}
\input{slides.tex}
\end{document}
""")
(HERE / "presentation.tex").write_text(preamble, encoding="utf-8")
subprocess.run(["latexmk", "-pdf", "-interaction=nonstopmode", "-halt-on-error", "presentation.tex"],
               cwd=HERE, check=True)
