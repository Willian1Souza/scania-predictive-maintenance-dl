
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import json

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from inferencia_scania import (
    RAIZ,
    DATA,
    MODELO_PATH,
    BUNDLE_PATH,
    calcular_hash,
    carregar_bundle,
    extrair_tensores,
    normalizar,
    aplicar_calibracao,
    decidir_classes
)

AVALIACAO = RAIZ / "resultados" / "avaliacao_final"
RESULTADOS = RAIZ / "resultados" / "explicabilidade"

CASOS = [
    ("Acerto 1 - Operacao normal", 0, 0),
    ("Acerto 2 - Alerta avancado", 3, 3),
    ("Acerto 3 - Maior urgencia", 4, 4),
    ("Erro 1 - Falso alarme", 0, 4),
    ("Erro 2 - Risco nao detectado", 4, 0),
    ("Erro 3 - Urgencia superestimada", 2, 4)
]


def verificar_experimento():

    with open(
        AVALIACAO / "manifesto_teste.json",
        encoding="utf-8"
    ) as arquivo:

        manifesto = json.load(arquivo)

    if manifesto["status"] != "concluido":
        raise RuntimeError(
            "A avaliacao final nao foi concluida."
        )

    artefatos = {
        "modelo_sha256": MODELO_PATH,
        "bundle_sha256": BUNDLE_PATH,
        "script_inferencia_sha256":
            RAIZ / "src" / "inferencia_scania.py"
    }

    for chave, caminho in artefatos.items():

        if calcular_hash(caminho) != manifesto[chave]:
            raise RuntimeError(
                f"Artefato modificado: {caminho.name}"
            )

    print("Artefatos originais verificados.")


def selecionar_casos(previsoes):

    selecionados = []

    for nome, classe_real, classe_prevista in CASOS:

        candidatos = previsoes[
            (previsoes["classe_real"] == classe_real)
            & (
                previsoes["classe_prevista"]
                == classe_prevista
            )
        ].sort_values("vehicle_id")

        if candidatos.empty:
            raise RuntimeError(
                f"Nenhum veiculo encontrado para {nome}"
            )

        caso = candidatos.iloc[0].to_dict()

        caso["caso"] = nome
        caso["total_candidatos"] = len(candidatos)

        selecionados.append(caso)

    return selecionados


def inferir(modelo, bundle, X):

    X_norm = normalizar(
        X,
        bundle["mediana"],
        bundle["iqr"]
    )

    probabilidades = modelo.predict(
        X_norm,
        batch_size=32,
        verbose=0
    )

    probabilidades = aplicar_calibracao(
        probabilidades,
        float(bundle["temperatura"].item()),
        bundle["razao_prior"]
    )

    decisoes, custos = decidir_classes(
        probabilidades,
        bundle["matriz_custo"]
    )

    return probabilidades, decisoes, custos


def analisar_caso(
    modelo,
    bundle,
    X,
    caso,
    colunas,
    quantidade_leituras
):

    probabilidades, decisoes, custos = inferir(
        modelo,
        bundle,
        X[np.newaxis, ...]
    )

    p_original = probabilidades[0]
    classe_original = int(decisoes[0])
    custo_original = custos[0]

    p_registrada = np.array([
        caso[f"probabilidade_classe_{c}"]
        for c in range(5)
    ])

    if classe_original != int(caso["classe_prevista"]):
        raise RuntimeError(
            "A decisao original nao foi reproduzida."
        )

    if not np.allclose(
        p_original,
        p_registrada,
        atol=1e-5,
        rtol=1e-4
    ):
        raise RuntimeError(
            "Probabilidades diferentes do teste registrado."
        )

    alternativas = np.argsort(custo_original)

    alternativa = int(alternativas[1])

    margem_original = float(
        custo_original[alternativa]
        - custo_original[classe_original]
    )

    n_features = len(colunas)

    perturbacoes = np.repeat(
        X[np.newaxis, ...],
        n_features,
        axis=0
    )

    seq_len = X.shape[0]

    padding = max(
        0,
        seq_len - quantidade_leituras
    )

    for j in range(n_features):

        trajetoria = X[:, j].copy()

        trajetoria[padding:] = bundle["mediana"][j]

        delta = np.diff(
            trajetoria,
            prepend=trajetoria[:1]
        )

        perturbacoes[j, :, j] = trajetoria

        perturbacoes[
            j,
            :,
            j + n_features
        ] = delta

    probs_pert, classes_pert, custos_pert = inferir(
        modelo,
        bundle,
        perturbacoes
    )

    registros = []

    for j, atributo in enumerate(colunas):

        margem_perturbada = float(
            custos_pert[j, alternativa]
            - custos_pert[j, classe_original]
        )

        impacto = (
            margem_original - margem_perturbada
        )

        registros.append({
            "caso": caso["caso"],
            "vehicle_id": int(caso["vehicle_id"]),
            "atributo": str(atributo),
            "classe_real": int(caso["classe_real"]),
            "classe_original": classe_original,
            "classe_perturbada": int(classes_pert[j]),
            "alternativa_original": alternativa,
            "margem_original": margem_original,
            "margem_perturbada": margem_perturbada,
            "impacto_margem": impacto,
            "importancia_absoluta": abs(impacto),
            "mudou_decisao": bool(
                classes_pert[j] != classe_original
            ),
            "probabilidade_original": float(
                p_original[classe_original]
            ),
            "probabilidade_perturbada": float(
                probs_pert[j, classe_original]
            )
        })

    importancia = pd.DataFrame(
        registros
    ).sort_values(
        "importancia_absoluta",
        ascending=False
    )

    resumo = {
        "caso": caso["caso"],
        "vehicle_id": int(caso["vehicle_id"]),
        "classe_real": int(caso["classe_real"]),
        "classe_prevista": classe_original,
        "acerto": bool(
            caso["classe_real"] == classe_original
        ),
        "probabilidades": p_original.tolist(),
        "custos_esperados": custo_original.tolist(),
        "alternativa_original": alternativa,
        "margem_original": margem_original,
        "custo_real": float(caso["custo_modelo"]),
        "total_candidatos": int(
            caso["total_candidatos"]
        ),
        "atributos_testados": n_features,
        "atributos_que_mudaram_decisao": int(
            importancia["mudou_decisao"].sum()
        ),
        "principais_atributos": (
            importancia.head(5).to_dict("records")
        )
    }

    return resumo, importancia


def gerar_graficos(resultados):

    fig, eixos = plt.subplots(
        2,
        3,
        figsize=(18, 10)
    )

    for ax, (resumo, importancia) in zip(
        eixos.flat,
        resultados
    ):

        top = importancia.head(5).iloc[::-1]

        cores = [
            "#2563eb" if valor >= 0 else "#dc2626"
            for valor in top["impacto_margem"]
        ]

        ax.barh(
            top["atributo"],
            top["impacto_margem"],
            color=cores
        )

        ax.axvline(
            0,
            color="#555555",
            linewidth=0.8
        )

        ax.set_title(
            resumo["caso"],
            fontsize=11,
            fontweight="bold"
        )

        ax.set_xlabel(
            "Impacto na margem de custo"
        )

        ax.grid(
            axis="x",
            alpha=0.2
        )

    fig.suptitle(
        "SCANIA - Explicabilidade local de seis previsoes",
        fontsize=18,
        fontweight="bold"
    )

    fig.tight_layout(
        rect=[0, 0, 1, 0.95]
    )

    fig.savefig(
        RESULTADOS / "xai_seis_casos.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


def gerar_relatorio(resultados):

    linhas = [
        "# Explicabilidade Local - CNN-BiGRU",
        "",
        "## Metodologia",
        "",
        "Foram selecionados tres acertos e tres erros "
        "das previsoes registradas no teste oficial.",
        "",
        "Em cada categoria foi escolhido o veiculo "
        "com menor identificador, evitando selecao "
        "baseada na magnitude das explicacoes.",
        "",
        "A tecnica utilizada foi perturbacao local "
        "por atributo, substituindo sua trajetoria "
        "pela mediana do treinamento e recalculando "
        "os deltas temporais correspondentes.",
        "",
        "A rede neural, a normalizacao, a calibracao "
        "e a matriz de custos permaneceram congeladas.",
        "",
        "Impactos positivos indicam que a perturbacao "
        "reduziu a vantagem da decisao original sobre "
        "a segunda melhor alternativa original.",
        "",
        "Impactos negativos indicam o efeito contrario.",
        "",
        "## Casos analisados",
        ""
    ]

    for resumo, importancia in resultados:

        linhas.extend([
            f"### {resumo['caso']}",
            "",
            f"- Veiculo: {resumo['vehicle_id']}",
            f"- Classe real: {resumo['classe_real']}",
            f"- Classe prevista: {resumo['classe_prevista']}",
            f"- Custo observado: {resumo['custo_real']:.2f}",
            f"- Margem original: {resumo['margem_original']:.4f}",
            f"- Candidatos da categoria: "
            f"{resumo['total_candidatos']}",
            f"- Atributos que alteraram a decisao: "
            f"{resumo['atributos_que_mudaram_decisao']}",
            "",
            "**Probabilidades calibradas:**",
            ""
        ])

        for classe, prob in enumerate(
            resumo["probabilidades"]
        ):

            linhas.append(
                f"- Classe {classe}: {prob:.2%}"
            )

        linhas.extend([
            "",
            "**Atributos de maior influencia local:**",
            "",
            "| Atributo | Impacto na margem | "
            "Classe apos perturbacao |",
            "|---|---:|---:|"
        ])

        for _, atributo in importancia.head(5).iterrows():

            linhas.append(
                f"| {atributo['atributo']} "
                f"| {atributo['impacto_margem']:.4f} "
                f"| {atributo['classe_perturbada']} |"
            )

        principal = importancia.iloc[0]

        linhas.extend([
            "",
            f"O atributo {principal['atributo']} "
            "apresentou a maior sensibilidade local "
            "entre os atributos investigados.",
            ""
        ])

        if principal["mudou_decisao"]:

            linhas.append(
                "A perturbacao desse atributo alterou "
                "a classe recomendada pelo modelo."
            )

        else:

            linhas.append(
                "A perturbacao desse atributo alterou "
                "a margem de custo, mas preservou "
                "a classe recomendada."
            )

        if resumo["acerto"]:

            linhas.append(
                "A previsao coincidiu com a classe real, "
                "mas isso nao comprova que os atributos "
                "utilizados tenham relacao causal "
                "com a falha."
            )

        elif resumo["classe_prevista"] == 0:

            linhas.append(
                "O modelo nao recomendou uma intervencao "
                "apesar da existencia de risco. "
                "Esse erro pode provocar custos elevados."
            )

        elif resumo["classe_real"] == 0:

            linhas.append(
                "O modelo recomendou uma intervencao "
                "para um veiculo da classe zero, "
                "caracterizando um falso alarme."
            )

        else:

            linhas.append(
                "O modelo detectou risco, mas atribuiu "
                "uma classe de urgencia incorreta."
            )

        linhas.append("")

    linhas.extend([
        "## Investigacao de atalhos e limitacoes",
        "",
        "Os atributos sao anonimizados, impossibilitando "
        "uma interpretacao mecanica direta de todos eles.",
        "",
        "A importancia local demonstra sensibilidade "
        "do modelo, nao causalidade.",
        "",
        "A perturbacao pode gerar combinacoes de "
        "atributos pouco realistas devido a correlacoes "
        "entre as variaveis operacionais.",
        "",
        "Uma influencia elevada de time_step pode "
        "indicar dependencia da idade operacional "
        "e merece investigacao adicional.",
        "",
        "Os seis casos ilustram diferentes tipos de "
        "decisao, mas nao representam estatisticamente "
        "todo o conjunto de teste.",
        "",
        "Nenhum resultado desta analise foi utilizado "
        "para reajustar o modelo."
    ])

    (
        RESULTADOS / "relatorio_xai.md"
    ).write_text(
        "\n".join(linhas),
        encoding="utf-8"
    )


def main():

    print("=" * 65)
    print("SCANIA - EXPLICABILIDADE LOCAL")
    print("=" * 65)

    RESULTADOS.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\n[1/6] Verificando artefatos congelados...")

    verificar_experimento()

    print("\n[2/6] Selecionando tres acertos e tres erros...")

    previsoes = pd.read_csv(
        AVALIACAO / "previsoes_teste.csv"
    )

    casos = selecionar_casos(previsoes)

    for caso in casos:

        print(
            caso["caso"],
            "| Veiculo:",
            int(caso["vehicle_id"])
        )

    print("\n[3/6] Carregando modelo e dados operacionais...")

    modelo, bundle = carregar_bundle()

    ids, X, _, colunas = extrair_tensores(
        DATA / "test_operational_readouts.csv",
        seq_len=int(bundle["seq_len"].item()),
        colunas_esperadas=bundle["feature_cols"]
    )

    contagens = pd.read_csv(
        DATA / "test_operational_readouts.csv",
        usecols=["vehicle_id"]
    )["vehicle_id"].value_counts()

    indice_veiculos = {
        int(vid): idx
        for idx, vid in enumerate(ids)
    }

    print("\n[4/6] Calculando explicabilidade local...")

    resultados = []

    for caso in casos:

        vid = int(caso["vehicle_id"])

        print("\n" + caso["caso"])

        resumo, importancia = analisar_caso(
            modelo,
            bundle,
            X[indice_veiculos[vid]],
            caso,
            colunas,
            int(contagens.loc[vid])
        )

        resultados.append(
            (resumo, importancia)
        )

        print("Veiculo:", vid)

        print(
            "Classe real:",
            resumo["classe_real"]
        )

        print(
            "Classe prevista:",
            resumo["classe_prevista"]
        )

        print(
            "Atributos que alteraram a decisao:",
            resumo["atributos_que_mudaram_decisao"]
        )

        print(
            importancia[
                [
                    "atributo",
                    "impacto_margem",
                    "classe_perturbada"
                ]
            ].head(5).to_string(index=False)
        )

    print("\n[5/6] Salvando resultados e graficos...")

    pd.concat(
        [importancia for _, importancia in resultados],
        ignore_index=True
    ).to_csv(
        RESULTADOS / "importancia_local.csv",
        index=False
    )

    pd.DataFrame([
        {
            chave: valor
            for chave, valor in resumo.items()
            if chave not in [
                "probabilidades",
                "custos_esperados",
                "principais_atributos"
            ]
        }
        for resumo, _ in resultados
    ]).to_csv(
        RESULTADOS / "resumo_seis_casos.csv",
        index=False
    )

    with open(
        RESULTADOS / "seis_casos_xai.json",
        "w",
        encoding="utf-8"
    ) as arquivo:

        json.dump(
            [resumo for resumo, _ in resultados],
            arquivo,
            indent=4,
            ensure_ascii=False,
            allow_nan=False
        )

    gerar_graficos(resultados)

    print("\n[6/6] Gerando relatorio interpretativo...")

    gerar_relatorio(resultados)

    print("\nResultados salvos em:", RESULTADOS)

    print("Modelo e calibracao preservados.")

    print("Nenhum retreinamento realizado.")

    print("\nEXPLICABILIDADE LOCAL CONCLUIDA.")


if __name__ == "__main__":
    main()
