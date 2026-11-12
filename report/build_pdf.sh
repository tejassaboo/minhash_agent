#!/usr/bin/env bash
# Build report/REPORT.pdf from report/REPORT.md with pandoc + xelatex (no network, no matplotlib).
# Figures: REPORT.md references the SVGs as written by `python3 -B -m experiments report`, e.g.
#   ![Efficiency vs accuracy](../results/figures/eff_vs_acc.svg)
# which renders on GitHub as-is; for the PDF every results/figures/*.svg is converted to a vector
# PDF with the stdlib renderer experiments/svg.py (to_pdf) and the image link is rewritten to it.
# Usage: report/build_pdf.sh [FILE.md]   (default REPORT.md next to this script; writes FILE.pdf)
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
SUB="$(dirname "$HERE")"
SRC="$(cd "$(dirname "${1:-$HERE/REPORT.md}")" && pwd)/$(basename "${1:-REPORT.md}")"
OUT="${SRC%.md}.pdf"
export PATH="$PATH:/Library/TeX/texbin"   # MacTeX installs xelatex here
for tool in pandoc xelatex python3; do
  command -v "$tool" >/dev/null || { echo "$tool not found" >&2; exit 1; }
done
if grep -q '^author: "\[Name, NetID\]"' "$SRC"; then
  echo "warning: the author line in $(basename "$SRC") is still the [Name, NetID] placeholder" >&2
fi
WORK="$(mktemp -d "${TMPDIR:-/tmp}/report-build.XXXXXX")"
trap 'rm -rf "$WORK"' EXIT

shopt -s nullglob
svgs=("$SUB"/results/figures/*.svg)
if ((${#svgs[@]})); then
  (cd "$SUB" && python3 -B -m experiments.svg "$WORK/fig" "${svgs[@]}")
fi
export FIGPDF="$WORK/fig"

# Lua filter: (1) an .svg image becomes its converted PDF (matched by file name); (2) inline code
# becomes \texttt with break points after _ / - . : , so long ids and paths wrap in table cells.
cat > "$WORK/report.lua" <<'LUA'
local esc = {
  ["\\"] = "\\textbackslash{}", ["{"] = "\\{", ["}"] = "\\}", ["$"] = "\\$", ["&"] = "\\&",
  ["#"] = "\\#", ["^"] = "\\^{}", ["%"] = "\\%", ["~"] = "\\textasciitilde{}",
  ["_"] = "\\_\\allowbreak{}", ["/"] = "/\\allowbreak{}", ["-"] = "-\\allowbreak{}",
  [":"] = ":\\allowbreak{}", ["."] = ".\\allowbreak{}", [","] = ",\\allowbreak{}",
}
function Image(el)
  local name = el.src:match("([^/]+)%.svg$")
  if name and FORMAT:match("latex") then
    local pdf = os.getenv("FIGPDF") .. "/" .. name .. ".pdf"
    if io.open(pdf, "r") then el.src = pdf
    else io.stderr:write("warning: no converted figure for " .. el.src .. "\n") end
  end
  return el
end
function Code(el)
  if not FORMAT:match("latex") then return nil end
  local out = {}
  for _, cp in utf8.codes(el.text) do
    local ch = utf8.char(cp)
    out[#out + 1] = esc[ch] or ch
  end
  return pandoc.RawInline("latex", "\\texttt{" .. table.concat(out) .. "}")
end
LUA

cat > "$WORK/header.tex" <<'TEX'
\usepackage{etoolbox}
\usepackage{float}
\floatplacement{figure}{H}
\AtBeginEnvironment{longtable}{\footnotesize}
\setlength{\emergencystretch}{3em}
\usepackage{newunicodechar}
\newunicodechar{→}{\ensuremath{\rightarrow}}
\newunicodechar{≥}{\ensuremath{\geq}}
\newunicodechar{≤}{\ensuremath{\leq}}
\newunicodechar{∪}{\ensuremath{\cup}}
\newunicodechar{τ}{\ensuremath{\tau}}
\newunicodechar{≈}{\ensuremath{\approx}}
\newunicodechar{×}{\ensuremath{\times}}
TEX

(cd "$(dirname "$SRC")" && pandoc "$SRC" \
  --from markdown+pipe_tables+yaml_metadata_block+implicit_figures \
  --pdf-engine=xelatex \
  --resource-path="$(dirname "$SRC"):$SUB" \
  --lua-filter="$WORK/report.lua" \
  --include-in-header="$WORK/header.tex" \
  -V documentclass=article -V fontsize=10pt -V geometry:margin=1.8cm \
  -V mainfont=Palatino -V monofont=Menlo -V monofontoptions=Scale=0.85 \
  -V colorlinks=true -V linkcolor=blue -V urlcolor=blue \
  -o "$OUT")
echo "wrote $OUT"
