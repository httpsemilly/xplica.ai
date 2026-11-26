"""Xplica.ai no Modal.

Duas partes:
  1. Analisador (GPU T4): roda o core.py com o modelo do cenario 3
     (classificacao + LIME com 1000 amostras/10 palavras + spaCy).
  2. Interface (CPU): tela em Gradio que chama o Analisador.

Uso (dentro da pasta app/, com o ambiente virtual ativo):
  modal serve modal_app.py    -> link temporario para testar (Ctrl+C encerra)
  modal deploy modal_app.py   -> link fixo, publicado
"""
from pathlib import Path

import modal

PASTA = Path(__file__).parent
MODEL_REPO = "httpsemilly/xplica-bertimbau-scenario3"
TOKENIZER_NAME = "neuralmind/bert-base-portuguese-cased"
SPACY_WHL = (
    "https://github.com/explosion/spacy-models/releases/download/"
    "pt_core_news_sm-3.8.0/pt_core_news_sm-3.8.0-py3-none-any.whl"
)

app = modal.App("xplica-ai")


def baixar_modelos():
    """Roda uma vez, na montagem da imagem: deixa modelo e tokenizer salvos nela."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    AutoTokenizer.from_pretrained(TOKENIZER_NAME, do_lower_case=False)
    AutoModelForSequenceClassification.from_pretrained(MODEL_REPO)


# ---------- Parte 1: analisador na GPU ----------
imagem_gpu = (
    modal.Image.debian_slim(python_version="3.13")
    .pip_install(
        "torch==2.13.0",
        "transformers==5.16.1",
        "lime==0.2.0.1",
        "spacy==3.8.16",
        "numpy>=2.1,<3",
        SPACY_WHL,
    )
    .run_function(baixar_modelos)
    .add_local_file(PASTA / "core.py", "/root/core.py")
)


@app.cls(image=imagem_gpu, gpu="T4", scaledown_window=120, timeout=600)
class Analisador:
    @modal.enter()
    def carregar(self):
        from core import Analyzer

        self.analyzer = Analyzer(model_repo=MODEL_REPO)

    @modal.method()
    def analisar(self, texto: str) -> dict:
        return self.analyzer.analyze(texto)


# ---------- Parte 2: interface Gradio ----------
imagem_web = (
    modal.Image.debian_slim(python_version="3.13")
    .pip_install("gradio==6.30.0", "fastapi[standard]==0.143.2", "pandas>=2.2,<4")
    .add_local_file(PASTA / "baselines.json", "/root/baselines.json")
)

# (chave no core.py, rotulo, fator de exibicao, casas decimais)
# As 10 caracteristicas analisadas na Secao 6.2 do artigo.
METRICAS = [
    ("total_tokens", "Total de tokens", 1, 0),
    ("avg_sentence_length", "Palavras por frase", 1, 1),
    ("propn_ratio", "Substantivos próprios (%)", 100, 1),
    ("per_ratio", "Entidades: pessoas (%)", 100, 2),
    ("org_ratio", "Entidades: organizações (%)", 100, 2),
    ("adj_ratio", "Adjetivos (%)", 100, 1),
    ("adv_ratio", "Advérbios (%)", 100, 1),
    ("emotiveness", "Emotividade", 1, 3),
    ("stop_ratio", "Stop words (%)", 100, 1),
    ("weekday_ratio", "Dias da semana (%)", 100, 2),
]

# Icones dos mini blocos do bloco 4 (desenhados em SVG, na cor laranja da lupa)
ICONE_TOKENS = """<svg width="22" height="22" viewBox="0 0 24 24" aria-hidden="true">
  <path d="M6 2h8l5 5v13a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2z" fill="#F97316"/>
  <path d="M8 9h4M8 13h8M8 17h8" stroke="white" stroke-width="1.8" stroke-linecap="round"/>
</svg>"""
ICONE_FRASES = """<svg width="22" height="22" viewBox="0 0 24 24" aria-hidden="true">
  <path d="M4 4h16a2 2 0 0 1 2 2v10a2 2 0 0 1-2 2H10l-5 4v-4H4a2 2 0 0 1-2-2V6a2 2 0 0 1 2-2z"
        fill="#F97316"/>
  <circle cx="8" cy="11" r="1.4" fill="white"/>
  <circle cx="12" cy="11" r="1.4" fill="white"/>
  <circle cx="16" cy="11" r="1.4" fill="white"/>
</svg>"""
ICONE_PROPRIOS = """<svg width="22" height="22" viewBox="0 0 24 24" aria-hidden="true">
  <circle cx="12" cy="8" r="4.5" fill="#F97316"/>
  <path d="M3.5 21.5a8.5 8.5 0 0 1 17 0z" fill="#F97316"/>
</svg>"""
ICONE_EMOTIVIDADE = """<svg width="22" height="22" viewBox="0 0 24 24" fill="none"
     aria-hidden="true">
  <circle cx="12" cy="12" r="9.5" stroke="#F97316" stroke-width="2.2"/>
  <circle cx="9" cy="10" r="1.3" fill="#F97316"/>
  <circle cx="15" cy="10" r="1.3" fill="#F97316"/>
  <path d="M8.5 14.5a4.5 4.5 0 0 0 7 0" stroke="#F97316" stroke-width="2.2"
        stroke-linecap="round"/>
</svg>"""

# Cabecalho do bloco 4 (numeracao, titulo e descricao)
CABECALHO_BLOCO_4 = """
<div style="display: flex; align-items: center; gap: 10px;">
  <span style="display: inline-flex; align-items: center; justify-content: center;
               width: 26px; height: 26px; border-radius: 50%;
               background: #F97316; color: white; font-weight: 700;">4</span>
  <span style="font-size: 1.15rem; font-weight: 700;">Características do texto</span>
</div>
<p style="margin: 8px 0 0; color: var(--body-text-color-subdued);">
  Veja como as características linguísticas da notícia se comparam às dos textos
  de referência.
</p>
"""


@app.function(image=imagem_web, max_containers=1, scaledown_window=600)
@modal.concurrent(max_inputs=100)
@modal.asgi_app()
def interface():
    import json

    import gradio as gr
    import pandas as pd
    from fastapi import FastAPI
    from gradio.routes import mount_gradio_app

    base = json.loads(Path("/root/baselines.json").read_text(encoding="utf-8"))
    analisador = Analisador()

    def formatar(valor, fator, casas):
        valor = valor * fator
        return int(round(valor)) if casas == 0 else round(valor, casas)

    def analisar(texto):
        texto = (texto or "").strip()
        if len(texto) < 20:
            raise gr.Error("Cole uma notícia com pelo menos 20 caracteres.")
        try:
            r = analisador.analisar.remote(texto)
        except Exception as erro:
            raise gr.Error(f"Não foi possível analisar o texto: {erro}")

        falsa = round(r["prob_fake"] * 100)
        verdadeira = round(r["prob_true"] * 100)
        eh_falsa = r["prob_fake"] >= 0.5
        titulo = "Provavelmente falsa" if eh_falsa else "Provavelmente verdadeira"
        classe = "falsa" if eh_falsa else "verdadeira"
        pontuacao = falsa if eh_falsa else verdadeira
        cor_numero = "#DC2626" if eh_falsa else "#16A34A"
        laranja = "#F97316"

        def barra(rotulo, valor):
            return f"""
            <div style="display: flex; align-items: center; gap: 14px; margin: 10px 0;">
              <span style="width: 90px; font-weight: 700;">{rotulo}</span>
              <div style="flex: 1; height: 12px; border-radius: 999px;
                          background: var(--background-fill-secondary);">
                <div style="width: {valor}%; height: 100%; border-radius: 999px;
                            background: {laranja};"></div>
              </div>
              <span style="width: 48px; text-align: right; font-weight: 700;">{valor}%</span>
            </div>"""

        resumo = f"""
        <div style="padding: 4px; color: var(--body-text-color);">
          <div style="display: flex; justify-content: space-between; align-items: center;
                      flex-wrap: wrap; gap: 10px; margin-bottom: 16px;">
            <div style="display: flex; align-items: center; gap: 10px;">
              <span style="display: inline-flex; align-items: center; justify-content: center;
                           width: 26px; height: 26px; border-radius: 50%;
                           background: {laranja}; color: white; font-weight: 700;">2</span>
              <span style="font-size: 1.15rem; font-weight: 700;">Resultado da análise</span>
            </div>
            <span style="padding: 8px 18px; border-radius: 999px; font-weight: 700;
                         background: rgba(249, 115, 22, 0.15); color: {laranja};">{titulo}</span>
          </div>
          <div style="display: flex; flex-wrap: wrap; align-items: center; gap: 24px;">
            <div style="flex: 1 1 220px; padding-right: 24px;
                        border-right: 1px solid var(--border-color-primary);">
              <div style="font-size: 4.5rem; font-weight: 800; line-height: 1.1;
                          color: {cor_numero};">{pontuacao}%</div>
              <div style="margin-top: 6px; color: var(--body-text-color-subdued);">
                Pontuação atribuída à classe de notícia {classe} pelo modelo.
              </div>
            </div>
            <div style="flex: 2 1 300px;">
              {barra("Falsa", falsa)}
              {barra("Verdadeira", verdadeira)}
            </div>
          </div>
          <div style="display: flex; align-items: center; gap: 10px; margin-top: 18px;
                      padding-top: 14px; border-top: 1px solid var(--border-color-primary);
                      color: var(--body-text-color-subdued); font-size: 0.9rem;">
            <svg width="18" height="18" viewBox="0 0 24 24" aria-hidden="true"
                 style="flex-shrink: 0;">
              <circle cx="12" cy="12" r="11" fill="currentColor"></circle>
              <rect x="11" y="10" width="2" height="7" rx="1"
                    style="fill: var(--block-background-fill);"></rect>
              <circle cx="12" cy="7" r="1.3"
                      style="fill: var(--block-background-fill);"></circle>
            </svg>
            <span>A pontuação representa a saída do classificador, não a probabilidade
            de a notícia ser realmente {classe}.</span>
          </div>
        </div>
        """

        lime = sorted(r["lime"], key=lambda item: item["weight"])
        lime_df = pd.DataFrame(
            {
                "palavra": [item["word"] for item in lime],
                "influência": [round(item["weight"], 4) for item in lime],
                "classe": [
                    "verdadeira" if item["weight"] > 0 else "falsa" for item in lime
                ],
            }
        )

        ling = r["linguistic"]
        linhas = []
        for chave, rotulo, fator, casas in METRICAS:
            linhas.append(
                {
                    "Métrica": rotulo,
                    "Seu texto": formatar(ling.get(chave, 0), fator, casas),
                    "Verdadeiras": formatar(base["true"][chave], fator, casas),
                    "Falsas humanas": formatar(base["human_fake"][chave], fator, casas),
                    "Falsas sintéticas": formatar(base["synthetic_fake"][chave], fator, casas),
                }
            )

        def br(valor):
            return str(valor).replace(".", ",")

        ref = base["true"]
        tokens = ling.get("total_tokens", 0)
        palavras_frase = ling.get("avg_sentence_length", 0)

        if tokens < ref["total_tokens"]:
            frase_tokens = "Texto menor que a mediana das notícias verdadeiras."
        elif tokens > ref["total_tokens"]:
            frase_tokens = "Texto maior que a mediana das notícias verdadeiras."
        else:
            frase_tokens = "Texto igual à mediana das notícias verdadeiras."

        if palavras_frase < ref["avg_sentence_length"]:
            frase_palavras = "Frases mais curtas que a mediana das notícias verdadeiras."
        elif palavras_frase > ref["avg_sentence_length"]:
            frase_palavras = "Frases mais longas que a mediana das notícias verdadeiras."
        else:
            frase_palavras = "Frases do mesmo tamanho da mediana das notícias verdadeiras."

        cartoes = [
            (ICONE_TOKENS, br(formatar(tokens, 1, 0)), "tokens", frase_tokens),
            (ICONE_FRASES, br(formatar(palavras_frase, 1, 1)), "palavras por frase",
             frase_palavras),
            (ICONE_PROPRIOS, br(formatar(ling.get("propn_ratio", 0), 100, 1)) + "%",
             "de substantivos próprios",
             "Proporção de substantivos próprios calculada para o texto."),
            (ICONE_EMOTIVIDADE, br(formatar(ling.get("emotiveness", 0), 1, 3)),
             "de emotividade", "Indicador de emotividade calculado para o texto."),
        ]
        html_cartoes = ""
        for icone, valor, unidade, frase in cartoes:
            html_cartoes += f"""
            <div style="border: 1px solid var(--border-color-primary); border-radius: 12px;
                        overflow: hidden; background: var(--block-background-fill);">
              <div style="display: flex; align-items: center; gap: 10px; padding: 12px;">
                <span style="display: inline-flex; align-items: center; justify-content: center;
                             flex-shrink: 0; width: 40px; height: 40px; border-radius: 50%;
                             background: rgba(249, 115, 22, 0.15);">{icone}</span>
                <div>
                  <div style="font-size: 1.5rem; font-weight: 800; line-height: 1.2;">{valor}</div>
                  <div style="font-size: 0.8rem; font-weight: 600;">{unidade}</div>
                </div>
              </div>
              <div style="padding: 10px 14px; text-align: center; font-size: 0.8rem;
                          color: var(--body-text-color-subdued);
                          border-top: 1px solid var(--border-color-primary);">{frase}</div>
            </div>"""

        linhas_tabela = ""
        for linha in linhas:
            celulas = "".join(
                f'<td style="padding: 8px 10px; text-align: right;">{br(v)}</td>'
                for v in list(linha.values())[1:]
            )
            linhas_tabela += f"""
                <tr>
                  <td style="padding: 8px 10px;">{linha["Métrica"]}</td>{celulas}
                </tr>"""

        caracteristicas = f"""
        <style>
          .xp-detalhes summary {{ list-style: none; }}
          .xp-detalhes summary::-webkit-details-marker {{ display: none; }}
          .xp-detalhes[open] .xp-seta {{ transform: rotate(180deg); }}
          .xp-tabela, .xp-tabela tr, .xp-tabela th, .xp-tabela td {{ border: none !important; }}
          .xp-tabela tbody tr {{ border-top: 1px solid var(--border-color-primary) !important; }}
        </style>
        <div style="padding: 4px; color: var(--body-text-color);">
          {CABECALHO_BLOCO_4}
          <div style="display: grid; gap: 12px; margin-top: 14px;
                      grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));">
            {html_cartoes}
          </div>
          <details class="xp-detalhes" style="margin-top: 16px;">
            <summary style="display: inline-flex; align-items: center; gap: 8px;
                            cursor: pointer; color: #F97316; font-weight: 600;">
              <svg class="xp-seta" width="16" height="16" viewBox="0 0 24 24" fill="none"
                   stroke="#F97316" stroke-width="3" stroke-linecap="round"
                   stroke-linejoin="round" style="transition: transform 0.2s;">
                <polyline points="6 9 12 15 18 9"></polyline>
              </svg>
              Ver todas as métricas
            </summary>
            <p style="margin: 12px 0 8px; font-size: 0.85rem;
                      color: var(--body-text-color-subdued);">
              Seu texto comparado às <b>medianas</b> do conjunto de teste para notícias
              verdadeiras, falsas humanas e falsas sintéticas.
            </p>
            <div style="overflow-x: auto;">
              <table class="xp-tabela"
                     style="width: 100%; border-collapse: collapse; font-size: 0.85rem;">
                <thead>
                  <tr style="font-weight: 700;">
                    <th style="padding: 8px 10px; text-align: left;">Métrica</th>
                    <th style="padding: 8px 10px; text-align: right;">Seu texto</th>
                    <th style="padding: 8px 10px; text-align: right;">Verdadeiras</th>
                    <th style="padding: 8px 10px; text-align: right;">Falsas humanas</th>
                    <th style="padding: 8px 10px; text-align: right;">Falsas sintéticas</th>
                  </tr>
                </thead>
                <tbody>{linhas_tabela}
                </tbody>
              </table>
            </div>
          </details>
        </div>
        """

        return resumo, lime_df, caracteristicas

    resumo_inicial = """
    <div style="padding: 4px; color: var(--body-text-color);">
      <div style="display: flex; align-items: center; gap: 10px; margin-bottom: 12px;">
        <span style="display: inline-flex; align-items: center; justify-content: center;
                     width: 26px; height: 26px; border-radius: 50%;
                     background: #F97316; color: white; font-weight: 700;">2</span>
        <span style="font-size: 1.15rem; font-weight: 700;">Resultado da análise</span>
      </div>
      <p style="margin: 0; color: var(--body-text-color-subdued);">
        O resultado aparecerá aqui depois que você colar uma notícia e clicar em Analisar.
      </p>
    </div>
    """

    caracteristicas_inicial = f"""
    <div style="padding: 4px; color: var(--body-text-color);">
      {CABECALHO_BLOCO_4}
      <p style="margin: 12px 0 0; color: var(--body-text-color-subdued);">
        As características aparecerão aqui depois da análise.
      </p>
    </div>
    """

    with gr.Blocks(title="Xplica.ai") as demo:
        gr.HTML(
            """
            <div style="padding: 8px 0 4px;">
              <div style="display: flex; align-items: center; gap: 14px;">
                <svg width="48" height="48" viewBox="0 0 24 24" fill="none"
                     stroke="#F97316" stroke-width="2.6" stroke-linecap="round"
                     aria-hidden="true">
                  <circle cx="10" cy="10" r="7"></circle>
                  <line x1="15.5" y1="15.5" x2="21" y2="21"></line>
                </svg>
                <h1 style="margin: 0; font-size: 2.6rem; font-weight: 800;
                           color: var(--body-text-color);">Xplica.ai</h1>
              </div>
              <p style="margin: 10px 0 14px; font-size: 1.05rem;
                        color: var(--body-text-color);">
                Analise características linguísticas de notícias em português e
                entenda quais elementos influenciaram a classificação do modelo.
              </p>
              <div style="display: flex; align-items: center; gap: 10px;
                          padding: 12px 16px; border-radius: 12px;
                          background: var(--background-fill-secondary);
                          color: var(--body-text-color-subdued); font-size: 0.9rem;">
                <svg width="18" height="18" viewBox="0 0 24 24" aria-hidden="true"
                     style="flex-shrink: 0;">
                  <circle cx="12" cy="12" r="11" fill="currentColor"></circle>
                  <rect x="11" y="10" width="2" height="7" rx="1"
                        style="fill: var(--background-fill-secondary);"></rect>
                  <circle cx="12" cy="7" r="1.3"
                          style="fill: var(--background-fill-secondary);"></circle>
                </svg>
                <span>A ferramenta identifica padrões associados a notícias falsas.
                Ela não verifica a veracidade das informações.</span>
              </div>
            </div>
            """
        )
        with gr.Column(variant="panel"):
            gr.HTML(
                """
                <div style="display: flex; align-items: center; gap: 10px;
                            padding: 4px 4px 0;">
                  <span style="display: inline-flex; align-items: center; justify-content: center;
                               width: 26px; height: 26px; border-radius: 50%;
                               background: #F97316; color: white; font-weight: 700;">1</span>
                  <span style="font-size: 1.15rem; font-weight: 700;
                               color: var(--body-text-color);">Cole a notícia para analisar</span>
                </div>
                """
            )
            entrada = gr.Textbox(
                label="Cole a notícia para analisar",
                show_label=False,
                lines=8,
                max_lines=20,
                placeholder=(
                    "Cole aqui o texto da notícia (mín. 20 caracteres). "
                    "O modelo analisa apenas os primeiros 512 tokens do texto…"
                ),
            )
        botao = gr.Button("Analisar", variant="primary")
        with gr.Column(variant="panel"):
            saida_resumo = gr.HTML(value=resumo_inicial)
        with gr.Column(variant="panel"):
            gr.HTML(
                """
                <div style="color: var(--body-text-color); padding: 4px 4px 0;">
                  <div style="display: flex; align-items: center; gap: 10px;">
                    <span style="display: inline-flex; align-items: center;
                                 justify-content: center; width: 26px; height: 26px;
                                 border-radius: 50%; background: #F97316; color: white;
                                 font-weight: 700;">3</span>
                    <span style="font-size: 1.15rem; font-weight: 700;">
                      O que influenciou a classificação?</span>
                  </div>
                  <p style="margin: 8px 0 12px; color: var(--body-text-color-subdued);">
                    O gráfico mostra quais palavras contribuíram para a classificação do modelo.
                  </p>
                  <div style="display: flex; flex-wrap: wrap; justify-content: center;
                              align-items: center; gap: 6px 22px; font-size: 0.85rem;">
                    <span style="display: inline-flex; align-items: center; gap: 6px;
                                 white-space: nowrap;">
                      <span style="width: 11px; height: 11px; border-radius: 50%;
                                   background: #16A34A;"></span>
                      Score positivo favorece classificação como verdadeira
                    </span>
                    <span style="display: inline-flex; align-items: center; gap: 6px;
                                 white-space: nowrap;">
                      <span style="width: 11px; height: 11px; border-radius: 50%;
                                   background: #DC2626;"></span>
                      Score negativo favorece classificação como falsa
                    </span>
                  </div>
                </div>
                """
            )
            saida_lime = gr.BarPlot(
                x="palavra",
                y="influência",
                color="classe",
                color_map={"verdadeira": "#16A34A", "falsa": "#DC2626"},
                colors_in_legend=[],
            )
        with gr.Column(variant="panel"):
            saida_ling = gr.HTML(value=caracteristicas_inicial)
        botao.click(
            analisar,
            inputs=entrada,
            outputs=[saida_resumo, saida_lime, saida_ling],
        )

    return mount_gradio_app(app=FastAPI(), blocks=demo, path="/")