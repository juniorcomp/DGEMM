# Configuração dos códigos alterados

Instruções preparadas em 15/11/2026. Os comandos abaixo são para uso posterior;
não foram executados nesta etapa, que foi exclusivamente estática.

## Digital e VHDL

É necessário Digital com integração GHDL e GHDL disponível no PATH.
Cada CPU precisa de sua própria biblioteca `work`, pois os projetos possuem
entidades com os mesmos nomes e interfaces diferentes.

1. Na pasta da CPU desejada, use `compile_vhdl.bat` para analisar as dependências.
   Os scripts existentes mudam para a própria pasta e analisam ALU, banco,
   decodificador, controle, pipeline, hazards, forwarding, comparador e PC.
   O script SIMD acrescenta banco/ALU/pipeline/forwarding vetoriais e o topo vetorial.
2. Inicie o Digital a partir dessa mesma pasta de projeto e abra `Circuito.dig`.
   O `CodeFile` é `riscv_cpu.vhd` na CPU básica e `riscv_cpu_vector.vhd` na SIMD;
   `--workdir=.` deve resolver para a pasta com a biblioteca recém-analisada.
3. Para o somador, inicie o Digital na pasta `Somador_Vetorial_VHDL` e abra
   `testbench.dig`, que referencia `vector_adder_subtractor.vhd`.

A interpretação de caminhos relativos pelo Digital não foi verificada aqui.
Se a instalação usar outro diretório de trabalho, selecione o fonte pelo campo
Code File e substitua `--workdir=.` pelo caminho absoluto da pasta da CPU entre
aspas, por exemplo `--workdir="D:\Paulo\Arquitetura de Computadores\Trabalho_RiscV_Digital_Basic"`.
Recompile as dependências na máquina de destino: o `work-obj08.cf` distribuído
não é evidência de uma compilação atual. Não compartilhe a biblioteca entre CPUs.

## DGEMM

A configuração C preservada tem como alvo Windows com GCC/MinGW-w64 e GNU Make
no PATH. Capítulos 3–6 exigem AVX2/FMA no processador; capítulo 6 exige OpenMP.
O uso de `_aligned_malloc` nas versões AVX continua específico deste ambiente.

Na pasta `DGEMM`, os alvos são `make ch2`, `make ch3`, `make ch4`, `make ch5`,
`make ch6` e `make mkl`. O coletor agora solicita esses alvos antes de executar
as versões compiladas. Os `.exe` já distribuídos não foram substituídos nesta
revisão; precisam ser recompilados para incorporar as alterações.

Para MKL, instale Intel oneAPI/MKL e prepare o ambiente com o `setvars.bat` da
instalação. Confira `MKLROOT` e `CMPLR_ROOT`. O Makefile usa `include`/`lib` dessas
raízes; `MKL/run.bat` acrescenta suas pastas `bin` ao PATH. Se a instalação
organizar as bibliotecas de outra forma, ajuste `MKL_INCLUDE`, `MKL_LIB_PATH`,
`INTEL_COMPILER_LIB_PATH` e `MKL_LIBS` pela linha de comando do make. A ligação
MKL com este GCC não foi verificada nesta revisão.

PyTorch precisa estar instalado no interpretador usado pelo coletor. Para usar
outro ambiente apenas nas versões PyTorch, defina `DGEMM_PYTHON` com o caminho
do seu `python.exe`. A versão GPU exige PyTorch com CUDA e uma GPU compatível.

Exemplo de coleta posterior: `python run_and_collect.py --versions chapter2 --num_iterations 1 --output_csv resultados_novos.csv`.
O tempo padrão continua em 60 segundos por rodada; o trabalho de validação
numérica ocorre antes e pode aumentar o tempo total do processo.

Os testes numéricos usam N=32/512 em C e N=32 em Python, com a mesma matriz por
coordenada. As restrições dos núcleos permanecem: capítulo 3 requer múltiplos de
4, capítulo 4 de 16 e capítulos 5–6 de 32; os tamanhos internos usados satisfazem
essas restrições. Não modifique N para valores arbitrários.

As medições anteriores em CSV continuam históricas. Esta revisão não gerou
medições nem confirmou resultados observados. Consulte
`VALIDACAO_ESTATICA_CODIGO.md`, incluindo o histórico e a correção dos dois achados.

O coletor retorna status 0 apenas quando todas as rodadas solicitadas têm sucesso.
Falhas ou indisponibilidades retornam status 1, preservando as linhas válidas no
CSV e exibindo totais separados de sucessos, falhas e indisponibilidades. Versões
desconhecidas ou iterações não positivas geram erro de argumento (status 2).
O script GPU usa status 3 especificamente quando CUDA não está disponível; essa
situação é reconhecida pelo coletor e não gera uma linha de medição. Para uma
coleta sem GPU, selecione explicitamente as versões desejadas em `--versions`.
