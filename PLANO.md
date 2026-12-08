# Porte da emulação de mesh: victory-rx580 0.3.2 → larp-amd 4.6

Mapa inicial por leitura de código. Nada foi compilado nem testado.
Caminhos: DOADORA = `crates/victory-*/src`, BASE = `crates/larp-*/src`. Linhas são aproximadas.

## Regras
- A emulação só liga sem mesh shader nativo. O caminho nativo não muda.
- Não copiar arquivos inteiros: os dois projetos divergiram muito.
- Um commit por etapa, sempre compilando (`cargo build --release`).
- Preservar licença GPL-3.0 e créditos (VIctory, Simo e forks citados).

## Etapa 0 – Linha de base
Compilar o 4.6 sem alterações e iniciar um repositório git.

## Etapa 1 – Detecção
- DOADORA: `gpu/host.rs` ~1385-1415; `shader/emit/lower.rs`: `set_emulate_mesh`, `emulate_mesh`, `set_barycentrics_supported`.
- BASE: `gpu/host.rs` `mesh_shaders()` (~6369) e a inicialização do device.
- Pronto quando: o log mostra `mesh=false barycentrics=false` na 5700 XT.

## Etapa 2 – Tradução dos shaders
- `shader/emit/shader.rs`: `MESH_EMU_SPACE`, `mesh_emu_cbv_handle`, `mesh_emu_uav_handle`, `mesh_emu_srv_handle`.
- `shader/emit/mod.rs`: `MeshEmulation`, `mesh_emu_tag`.
- `shader/emit/lower.rs`: `MeshEmuState`, `mesh_emu_prologue`, `mesh_emu_vs_for_ps`.
- BASE: encaixar ao lado de `mesh_prologue` (~6387), `mesh_request`, `mesh_counts_now`.
- Barycentrics: `EMULATED_BARYCENTRICS`, `EMULATED_CORNER`; na BASE, `barycentric()` (~4258) e `attributeAtVertex` (~12995).
- Cache: incluir a marca de emulação na chave (`gpu/shader_cache.rs`).
- Pronto quando: os shaders traduzidos passam no validador.

## Etapa 3 – Pipelines, buffers e desenho direto
- `gpu/pipeline/host.rs`: `EmulatedMeshPipeline`; na BASE, desviar antes de `mesh_pipeline` (~1174).
- `gpu/host.rs`: `MeshEmuBuffers`, `mesh_emu_buffers`, `emu_slot_to_uav`, `emu_slots_*`, `keep_emu_mesh`.
- `gpu/draw.rs`: `dispatch_emulated_mesh`, `emu_index_buffer`; na BASE, `dispatch_mesh` (~4829).
- Começar sem lotes (um desenho por vez).
- Slot de saída: usar 32 MB. As notas da DOADORA dizem que com 8 MB objetos sumiam.
- Pronto quando: geometria dos desenhos diretos aparece sem erro do device.

## Etapa 4 – Desenho indireto
- `gpu/indirect.rs`: `EMU_MESH_KIND`, `EMU_MESH_SLOT_BYTES`, `mesh_emu_meta`, `bound_emu_mesh`, `record_clamp_emu`.
- BASE: `ExecuteIndirect` em `gpu/draw.rs` (~6624).
- Portar junto os testes de indireto emulado da DOADORA.
- Pronto quando: entra no mundo sem `device removed`.

## Etapa 5 – Lotes e desempenho
- `gpu/indirect/batch.rs`: `place_emu`; `gpu/draw.rs`: `PendingEmuDraw`, `flush_emu_batch`.
- Só depois da etapa 4 estável.

## Fora do porte, a princípio
- Ajustes de wave32 (a 5700 XT tem waves de 32 e 64).
- Listas de passes pulados, mod menu e geração de quadros por iGPU.
- `emulate_pascal_bary`: verificar antes se o caminho de barycentrics depende dele.

## Em aberto
- Compute shaders recusados com `0x80070057` apareceram no build com patch. Verificar se ocorrem também aqui.
- Ray tracing: sem DXR, o 4.6 já desliga o RT do host (`gpu/rt.rs`, `make_ready`). Verificar se shaders com ray query ainda falham na criação do pipeline.
