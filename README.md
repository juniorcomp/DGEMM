# DGEMM — Otimizações Progressivas e Análise Arquitetural

**Disciplina:** EEL580 — Arquitetura de Computadores (UFRJ / Escola Politécnica)  
**Professor:** Diego Leonel Cadete Dutra  
**Turma:** 2026.2  
**Integrantes:**
- Jeson Wen Chen — DRE: 123051893
- João Batista Alves Brasil Junior — DRE: 121091172
- Paulo Cesar Vaz de Barros — DRE: 123105464

**Repositório Principal:** https://github.com/juniorcomp/arqcomp_26_2  
**Submódulo DGEMM:** https://github.com/juniorcomp/DGEMM

---

## Visão Geral

Este submódulo reúne as implementações, os validadores numéricos, os scripts de benchmark, os dados experimentais e o relatório em LaTeX do estudo de desempenho da multiplicação de matrizes densas em precisão dupla (**DGEMM**), seguindo a trilha *Going Faster* de Patterson e Hennessy (*Computer Organization and Design RISC-V Edition*, 2ª ed., 2021) e estendendo a investigação para bibliotecas especializadas e análise paramétrica.

### Estrutura do Módulo

| Caminho | Descrição |
| :--- | :--- |
| `Chapter1/main_algorithm.py` | Base em Python puro (Seção 1.10) |
| `Chapter2/main_algorithm.c` | Base escalar em C (Seção 2.21) |
| `Chapter3/main_algorithm.c` | Vetorização SIMD com AVX2 (Seção 3.8, adaptado para 256 bits) |
| `Chapter4/main_algorithm.c` | Desenrolamento de laço (`UNROLL = 4`) + FMA (Seção 4.13) |
| `Chapter5/main_algorithm.c` | Blocagem de cache (`BLOCKSIZE = 32`) + FMA (Seção 5.15) |
| `Chapter6/main_algorithm.c` | Paralelização *multithread* com OpenMP (Seção 6.13) |
| `MKL/main_algorithm.c` | Referência com Intel oneMKL (`cblas_dgemm`) |
| `PyTorch_CPU/main_algorithm.py` | Referência com PyTorch em CPU (`float64`) |
| `PyTorch_GPU/main_algorithm.py` | Referência com PyTorch em GPU CUDA (`float64`) |
| `validate_numeric.h` / `validate_numeric.py` | Validação numérica independente (`atol = rtol = 1e-10`) |
| `parametric_bench.c` / `run_parametric.py` | Validação e varredura paramétrica (`N`, `UNROLL`, `BLOCKSIZE`, threads) |
| `Makefile` / `run_and_collect.py` | Compilação e coleta automatizada dos benchmarks |
| `performance_results.csv` | 270 amostras da campanha principal ($N = 512$, 30 rodadas de 60 s) |
| `aggregated_performance_results.csv` | Estatísticas agregadas da campanha principal |
| `parametric_results.csv` | Resultados do estudo paramétrico (Intel Core i5-1334U, GCC 16.2.0) |
| `analise_desempenho.ipynb` | Notebook de análise exploratória e visualização |
| `Relatorio/` | Relatório final (`DGEMM.pdf`) e fonte LaTeX (`Relatorio/LaTeX/main.tex`) |

---

## Como Compilar e Executar

### Pré-requisitos
- **Windows:** GCC/MinGW-w64 com suporte a AVX2, FMA e OpenMP (ex.: WinLibs via `winget install -e --id BrechtSanders.WinLibs.POSIX.UCRT`) e Python 3.
- **Opcional:** Intel oneAPI/MKL (`MKLROOT` e `CMPLR_ROOT`) e PyTorch com CUDA.

### 1. Compilar capítulos individuais (Makefile)
```powershell
make ch2 ch3 ch4 ch5 ch6
```

### 2. Executar a campanha principal automatizada
```powershell
python run_and_collect.py --versions chapter2 chapter3 chapter4 chapter5 chapter6 --num_iterations 5 --output_csv resultados.csv
```

### 3. Executar a validação numérica e o estudo paramétrico
```powershell
python run_parametric.py
```
O script compila `parametric_bench.c` com `-O3 -mavx2 -mfma -fopenmp`, valida numericamente todas as 11 variantes (`atol = rtol = 1e-10`) e gera `parametric_results.csv` com as varreduras de $N \in \{64, 128, 256, 512, 1024\}$, `UNROLL` $\in \{1, 2, 4, 8\}$, `BLOCKSIZE` $\in \{16, 32, 64, 128\}$ e threads OpenMP ($1$ a $12$).

---

## Resumo dos Resultados Principais ($N = 512$)

| Versão | GFLOPS (Média ± DP) | Speedup vs. C (`chapter2`) |
| :--- | :---: | :---: |
| `chapter2` (C base) | 1,49 ± 0,01 | 1,00× |
| `chapter3` (AVX2) | 6,12 ± 0,05 | 4,11× |
| `chapter4` (Unroll + FMA) | 8,54 ± 0,28 | 5,74× |
| `chapter5` (Blocking 32) | 18,82 ± 0,06 | 12,66× |
| `chapter6` (OpenMP) | 84,44 ± 2,92 | 56,80× |
| `mkl` (Intel MKL) | 256,26 ± 26,95 | 172,37× |
| `pytorch_cpu` | 286,90 ± 7,33 | 192,98× |
| `pytorch_gpu` (CUDA FP64) | 392,52 ± 1,29 | 264,02× |

Mais detalhes, gráficos e análise microarquitetural completa em [Relatorio/LaTeX/main.tex](Relatorio/LaTeX/main.tex).
