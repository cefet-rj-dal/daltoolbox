# Planejamento — daltoolbox

Somente o que vem a seguir. O pacote R `daltoolbox` é a base do ecossistema DAL; o port Python
público é `pydaltoolbox`, que espelha suas classes (ver
`../../pydaltoolbox/develop/mapeamento.md`). Ao concluir um passo, registrar no histórico e
atualizar este arquivo.

**Estado de partida:** `daltoolbox` **1.4.727** (em `origin/main`), com `UFCIRJ` como instituição,
API de mineração de padrões simplificada, exemplos reestruturados (`notebooks/` → `examples/`, sem
`.docx`) e paridade R↔Python validada família a família junto do `pydaltoolbox`.

## Pendente — uniformização da paridade R↔Python

Fechar a uniformização da paridade entre os repositórios, conforme o plano em
`../../pydaltoolbox/develop/parity-uniformizacao.md` (artefatos R↔Python co-localizados,
referências externalizadas em JSON auto-contido). Mudanças de código que afetem a paridade são
sempre casadas com o `pydaltoolbox`.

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
- Não publicar no CRAN, commitar ou fazer push sem autorização explícita do Eduardo.
