# Relatório — DGEMM

- **PDF final:** [DGEMM.pdf](DGEMM.pdf)
- **Fonte LaTeX:** [LaTeX/main.tex](LaTeX/main.tex)
- **Recursos necessários:** `LaTeX/poli-logo.pdf` e `LaTeX/figs/speedup_evolution.png` (os demais gráficos são vetoriais gerados diretamente via TikZ no `main.tex`).

## Como Compilar

### Via Overleaf
Compacte o conteúdo da pasta `LaTeX/` (incluindo `main.tex`, `poli-logo.pdf` e a subpasta `figs/`) e importe como projeto no Overleaf usando o compilador `pdfLaTeX`.

### Localmente (`pdflatex`)
```powershell
Set-Location LaTeX
New-Item -ItemType Directory -Force build
pdflatex -interaction=nonstopmode -halt-on-error -output-directory=build main.tex
pdflatex -interaction=nonstopmode -halt-on-error -output-directory=build main.tex
Copy-Item -LiteralPath build/main.pdf -Destination '../DGEMM.pdf' -Force
```
