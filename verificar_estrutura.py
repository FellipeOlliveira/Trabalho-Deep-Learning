"""Confere se a pasta está pronta para executar cada notebook.

Uso (na pasta do projeto):
    python verificar_estrutura.py

Mostra, para cada notebook, se os pacotes e os arquivos de entrada necessários
estão presentes. Não executa nenhum notebook.
"""
import importlib.util
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parent

CSV_MOC = "output/mocambique_hidrometricas_diario_clima.csv"
PACOTES_MODELAGEM = ["numpy", "pandas", "matplotlib", "pyarrow", "xgboost", "torch"]

# (padrão do nome, extensão) procurado recursivamente em dados/ — igual à função localizar() do notebook de consolidação
ENTRADAS_CONSOLIDACAO = [("rela", ".xlsx"), ("maput", ".xlsx"), ("umbeluz", ".xlsx"),
                         ("barragens_semanal", ".xlsx"), ("dams key points", ".xlsx"),
                         ("inmacom_stations", ".csv")]

NOTEBOOKS = {
    "previsao_mocambique.ipynb": dict(pacotes=PACOTES_MODELAGEM, arquivos=[CSV_MOC]),
    "previsao_mocambique_base_vs_enriquecido_executado.ipynb": dict(pacotes=PACOTES_MODELAGEM, arquivos=[CSV_MOC]),
    "previsao_vazao_xgboost_lstm.ipynb": dict(
        pacotes=PACOTES_MODELAGEM, arquivos=["output/dataset_consolidado_clima.csv", CSV_MOC]),
    "mocambique_consolidacao_enriquecimento.ipynb": dict(
        pacotes=["numpy", "pandas", "matplotlib", "pyarrow", "geopandas", "requests", "openpyxl"],
        arquivos=[], padroes=ENTRADAS_CONSOLIDACAO, rede="https://archive-api.open-meteo.com (API do clima)"),
    "analise_bacias_mocambique.ipynb": dict(
        pacotes=["numpy", "pandas", "matplotlib", "seaborn", "geopandas", "plotly", "polars", "pygwalker", "openpyxl"],
        arquivos=["dados/Dados de Maputo, Umbeluzi e Incomati/Maput.xlsx",
                  "dados/Dados de Maputo, Umbeluzi e Incomati/Umbeluz.xlsx"],
        pastas_nao_vazias=["dados/Dados Goncalves"]),
}


def tem_pacote(nome):
    return importlib.util.find_spec(nome) is not None


def achar(prefixo, ext):
    base = RAIZ / "dados"
    return any(prefixo.lower() in p.name.lower() and not p.name.startswith("~$")
               for p in base.rglob(f"*{ext}")) if base.exists() else False


def main():
    print(f"Python {sys.version.split()[0]} | pasta: {RAIZ}\n")
    pronto_modelagem = True
    for nb, req in NOTEBOOKS.items():
        problemas = []
        if not (RAIZ / nb).exists():
            problemas.append(f"notebook ausente: {nb}")
        faltam = [p for p in req["pacotes"] if not tem_pacote(p)]
        if faltam:
            problemas.append("pacotes não instalados: " + ", ".join(faltam))
        for a in req.get("arquivos", []):
            if not (RAIZ / a).exists():
                problemas.append(f"arquivo ausente: {a}")
        for pref, ext in req.get("padroes", []):
            if not achar(pref, ext):
                problemas.append(f"em dados/ falta um arquivo '*{pref}*{ext}'")
        for pasta in req.get("pastas_nao_vazias", []):
            p = RAIZ / pasta
            if not p.exists() or not any(p.glob("*.xlsx")):
                problemas.append(f"pasta sem arquivos .xlsx: {pasta}")
        status = "OK   " if not problemas else "FALTA"
        print(f"[{status}] {nb}")
        for pr in problemas:
            print(f"          - {pr}")
        if req.get("rede"):
            print(f"          * precisa de internet: {req['rede']}")
        if problemas and nb in list(NOTEBOOKS)[:3]:
            pronto_modelagem = False
    print()
    print("Modelagem (3 primeiros notebooks):", "pronta para executar." if pronto_modelagem else "há pendências acima.")
    return 0 if pronto_modelagem else 1


if __name__ == "__main__":
    sys.exit(main())
