# Relatório - DGEMM

- PDF compilado: [DGEMM.pdf](DGEMM.pdf).
- Fonte editável: [LaTeX/main.tex](LaTeX/main.tex).
- Recurso necessário: `LaTeX/poli-logo.pdf`, com caminho relativo no fonte.

As referências bibliográficas foram removidas para inclusão manual posterior.
Edite `LaTeX/main.tex` diretamente. Esta cópia é independente dos arquivos
centrais em `Documentos/Relatorios2026_2/`; não há sincronização automática.

## Compilação

Com uma distribuição LaTeX e os pacotes usados no fonte, execute nesta pasta:

```powershell
Set-Location LaTeX
New-Item -ItemType Directory -Force build
pdflatex -interaction=nonstopmode -halt-on-error -output-directory=build main.tex
pdflatex -interaction=nonstopmode -halt-on-error -output-directory=build main.tex
Copy-Item -LiteralPath build/main.pdf -Destination '../DGEMM.pdf'
```

Os intermediários ficam em `LaTeX/build/`; o PDF de leitura fica nesta pasta.
A organização dos arquivos não executa os projetos nem representa nova
validação funcional. A comparação textual não foi repetida nesta etapa.
