# VeriClaim Beamer presentation

**Team `teamctb` · HANFAOUI Karim and KAFIF Imane** · HackShield Graduate Hackathon 2026

[Compiled PDF](presentation.pdf) · [Seven-minute speaking plan](RUN_OF_SHOW.md) · [Trainer and environment settings](config/)

The deck starts with the claim architecture and evidence schema. It follows the demo decision through vision, OCR, retrieval and fraud review, then shows Docker startup, clean-clone timings and measured routing results. The appendix holds the cost assumptions, dataset terms, training settings and experimental VLM results. [Docker validation](../README.md#docker-validation) · [Evaluation evidence](../results/SUBMISSION_COMPLIANCE.md)

Build with TeX Live, Python and Latexmk. Run py -3.12 latex/build.py from the repository root.

[Upstream template](https://github.com/carteeeltheboss/latexGeneratorFramework/blob/main/presentation_template.tex) is retained verbatim as [presentation_template.tex](presentation_template.tex). Its SHA-256 is DFD00DA4941AE11A14915EABCA2C1EE45F13CD62037B25EC3D30C0044AACD7D9. The build retains the Boadilla theme, logo positions, footer, and TikZ styles. Project slide content is in [slides.tex](slides.tex).

The QR PNGs were generated with the requested local qr.bat script. Both codes and the PDF hyperlinks point to the [GitHub submission branch](https://github.com/carteeeltheboss/HackShield-Graduate-Hackathon-2026-Data-AI-Challenge/tree/teamctb) and [Hugging Face model](https://huggingface.co/carteeeltheboss/HackShield-Graduate-Hackathon-2026-Data-AI-Challenge).

Brand assets use the AXA mark served by the AXA Global Business Services homepage and EMSI's published logo. The organizer illustration and generated estimate show the application without publishing dataset photos. [AXA GBS](https://www.axagbs.com/) · [EMSI](https://emsi.ma/)
