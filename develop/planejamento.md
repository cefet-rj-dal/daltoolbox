# Planejamento — daltoolbox

Somente o que vem a seguir. O pacote R `daltoolbox` é a base do ecossistema DAL; o port Python
público é `pydaltoolbox`, que espelha suas classes (ver
`../../pydaltoolbox/develop/parity.md`). Ao concluir um passo, registrar no histórico e
atualizar este arquivo.

**Estado de partida:** `daltoolbox` **1.4.747** (em `origin/main`, pareado com `pydaltoolbox 1.4.747`), com `UFCIRJ` como instituição,
API de mineração de padrões simplificada, exemplos reestruturados (`notebooks/` → `examples/`, sem
`.docx`) e paridade R↔Python validada família a família junto do `pydaltoolbox`.

## Autoridade de paridade e documentação

A documentação normativa de **paridade R↔Python** (`../../pydaltoolbox/develop/parity.md`,
incluindo o padrão transversal §11) e de **documentação, verificação e auditoria**
(`../../pydaltoolbox/develop/parity.md` (§4)) é governada pela versão em Python.
Mudanças de código que afetem a paridade são sempre casadas com o `pydaltoolbox`.

## Regras permanentes

- Bug em qualquer lado (R ou Python): localizar nos dois; pedir confirmação antes de corrigir.
- Documentação justa: cada classe com teoria + referência ao paper/autor original; onde o Python
  é canônico (back-implementation com ganho), a atribuição reflete isso. Sem alfinetadas na doc —
  remoção de dependência vai na mensagem de commit.
- Mesma entrada/split/seed nos dois lados; tolerância ligada ao mecanismo (exato quando há porte
  fiel; aproximado apenas com evidência).
- Trabalhar em `main`, sem branches órfãs.
- `devtools::document()` regenera `NAMESPACE`/`man`; rodar R de arquivo `.R` via `Rscript --vanilla`.
- Instalação a partir do GitHub pelo padrão `pak` (`pak::pak("cefet-rj-dal/daltoolbox")`).
- **Autoridade de documentação e paridade:** seguir `../../pydaltoolbox/develop/parity.md` (§4)
  e `../../pydaltoolbox/develop/parity.md` (versão Python é a fonte canônica).
- **Versionamento conduzido pelo Python (Boeing):** o pacote Python (`pydaltoolbox`) lidera a
  sequência Boeing (sempre ao menos uma sequência à frente do R, salvo quando já adiante). A cada
  atualização do R no CRAN, a versão R sobe para igualar a versão Python vigente; o próximo avanço
  volta a iniciar no Python.
- Não publicar no CRAN, commitar ou fazer push sem autorização explícita do Eduardo.
