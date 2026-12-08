# Emulação de mesh shaders: versões A e B

A emulação só liga numa placa sem mesh shaders nativos (RX 5700 XT, RX 500).
Numa placa com mesh shaders o caminho nativo não muda em nenhuma das versões.

> **Nenhuma das duas versões foi validada em hardware.** Compilar e passar nos
> testes não basta: as duas ainda precisam ser testadas na RX 5700 XT.

## Versões e commits

| | Versão A (referência) | Versão B |
|---|---|---|
| Etapas | 3 e 4 | 3, 4 e 5 |
| Lotes | não | sim |
| Log | `mesh_emu_version=3_4` | `mesh_emu_version=3_4_5` |
| Branch | `versao-a` | `versao-b` |
| Build pronta | `C:\porte\larp-amd-4.6\builds\mesh_emu_3_4\larp.exe` | `C:\porte\larp-amd-4.6\builds\mesh_emu_3_4_5\larp.exe` |

Commits:

```
c9b5d4b  Linha de base: larp-amd amd-4.6 sem alterações        (tag amd-4.6)
3477438  Adiciona PLANO.md do porte da emulação de mesh
27039a9  Etapa 1: detecção de mesh shaders e barycentrics
96c983d  Etapa 2: tradução de mesh shaders emulados
c07004f  Etapa 3: pipelines, buffers e draws diretos
453c653  Etapa 4: draws indiretos                               (tag etapas-3-4, branch main)
   ├── ada0126  Versão A: mesh_emu_version=3_4 nos logs          (branch versao-a)
   │      └── 1b8524c  Etapa 5: lotes (mesh_emu_version=3_4_5)   (branch versao-b)
   │             └── (este documento)
```

- A tag `etapas-3-4` aponta exatamente para `453c653`, o estado das etapas 3
  e 4 como foram entregues. Ela nunca muda.
- `versao-a` é `453c653` mais um commit que só acrescenta o identificador nos
  logs (`ada0126`); o comportamento é o mesmo.
- `versao-b` parte de `versao-a`: tudo o que está em A está em B, mais a
  etapa 5.

## Alternar entre as versões

Num só diretório (a pasta `target` é reaproveitada; a troca recompila só o
que mudou):

```powershell
cd C:\porte\larp-amd-4.6\larp-amd-amd-4.6
git switch versao-a      # ou: git switch versao-b
cargo build --release    # target\release\larp.exe
```

Ou em duas pastas, cada uma com a sua build (já criadas):

```powershell
cd C:\porte\larp-amd-4.6\larp-amd-versao-a   # worktree da branch versao-a
cargo build --release
cd C:\porte\larp-amd-4.6\larp-amd-amd-4.6    # branch versao-b
cargo build --release
```

Voltar ao estado exato das etapas 3 e 4, sem o commit de log:
`git switch --detach etapas-3-4`.

## Testar na placa

1. Copie o `larp.exe` de uma das pastas de `builds` para `Larp\bin\larp.exe`
   (guarde o original). O `VERSAO.txt` ao lado diz de qual commit ele saiu.
2. Rode o jogo e confira no log que a linha `host device: mesh shaders and
   barycentrics` diz `emulate_mesh=true` e o `mesh_emu_version` da build.
3. Depois troque pela outra build. O cache de shaders pode ficar: a tradução
   é a mesma nas duas versões.

Na versão B, a variável `LARP_MESH_EMU_BATCH` muda os lotes sem recompilar:

| Valor | Efeito |
|---|---|
| (não definida) | lotes de até 16 dispatches |
| `0` ou `1` | sem lotes: cada dispatch roda como na versão A |
| `N` (até 256) | lotes de até N dispatches |

Com `LARP_MESH_EMU_BATCH=0`, a versão B deve se comportar como a A. Se a B
falhar e a B com `0` não, o problema está nos lotes.

## O que coletar se algo der errado

`larp.exe zip-logs` gera `Larp\logs\larp-logs-*.zip`. Mande junto:

- qual build (`mesh_emu_version` e o `VERSAO.txt`) e, na B, o valor de
  `LARP_MESH_EMU_BATCH`;
- o driver da AMD e o que apareceu na tela (geometria faltando, piscando,
  travamento, *device removed*).

Linhas do log a procurar:

| Linha | O que indica |
|---|---|
| `host device: mesh shaders and barycentrics` | `mesh`, `barycentrics`, `emulate_mesh`, `mesh_emu_version` (e `mesh_emu_batch` na B) |
| `mesh emulation: output buffer made` | os buffers de saída foram criados |
| `mesh emulation: batches` (só B) | lotes gravados e dispatches por lote (no 1º, 1.000º, 100.000º flush) |
| `host pipeline (mesh emulation, ...): refused` | um pipeline emulado foi recusado pelo driver |
| `host root signature (mesh emulation, ...): refused` | idem, na root signature |
| `mesh emulation: ...dropped...` | um dispatch emulado foi descartado (e por quê) |
| `mesh emulation: no record preparation` | o shader dos registros indiretos não compilou |
| `mesh emulation: an indirect record's groups past the parts...` | (A) um registro indireto pode ter mais grupos do que é desenhado |
| `0x887A0005`, `device removed` | a placa foi removida: anexar o log inteiro |

## Diferenças entre as versões

**Versão A (etapas 3 e 4).** Cada dispatch emulado roda na hora, em partes do
buffer de saída de 32 MB. Cada parte faz o compute pass, uma barreira, o draw
e outra barreira. Um registro indireto roda em até 16 partes.

**Versão B (etapa 5).**

- **Lotes.** Os dispatches emulados que o título faz em sequência, só com
  estado definido entre eles, esperam num lote (`PendingEmuDraw`).
  `flush_emu_batch` grava todos os compute passes, uma barreira e todos os
  draws, na ordem do título.
- **Bancos.** Os lotes alternam entre dois bancos de 32 MB (64 MB de VRAM no
  total, contra 32 MB na A).
- **Indiretos.** `place_emu` põe os registros indiretos no lote; os argumentos
  são escritos no flush.
- **Limite dos indiretos.** Um registro indireto em lote comporta pelo menos
  710 grupos (as faixas da doadora); os grupos além disso não são desenhados.
  A versão A não tem esse limite, porque reaproveita o buffer inteiro a cada
  parte.

### Diferenças em relação à doadora (victory-rx580 0.3.4)

- **Draws e dispatches comuns gravam o lote antes deles.** A doadora não faz
  isso e pode desenhar fora da ordem do título. Aqui, toda chamada que grava na
  lista do host grava o lote antes; só as que apenas definem estado o mantêm
  (`with_state_deferred` em `list.rs`). Mudar os heaps de views também grava o
  lote.
- **`place_emu` não usa a tabela de jobs em memória de upload.** Na doadora ela
  faz parte do clamp indireto em lote, que a base não tem. Aqui cada job vira
  um pequeno dispatch no flush, todos antes de uma única barreira.
- **Ficaram de fora** os modos opcionais da doadora: registros "packed",
  múltiplos `ExecuteIndirect` por chamada, compactação por wave e índices.
