"""
Interface web de l'assistant documentaire RAG.

Lancement : python app.py
Puis ouvrir http://127.0.0.1:5000 dans le navigateur.
"""

import html
import os
import re

import markdown
from flask import Flask, render_template_string, request
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_groq import ChatGroq

import rag  # réutilise les fonctions de rag.py (index, recherche, prompt)

for cle in ("GOOGLE_API_KEY", "GROQ_API_KEY"):
    if not os.getenv(cle):
        raise SystemExit(f"Clé {cle} introuvable dans le fichier .env.")

# Chargé une seule fois au démarrage du serveur
embeddings = GoogleGenerativeAIEmbeddings(model=rag.MODELE_EMBEDDINGS)
index = rag.charger_index(embeddings)
chaine = rag.PROMPT | ChatGroq(model=rag.MODELE_LLM, temperature=0)
documents = sorted({m["source"] for m in index})

app = Flask(__name__)

PAGE = """
<!doctype html>
<html lang="fr">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Assistant documentaire</title>
<style>
  :root { --bleu: #1f4e79; --gris: #6b7280; --fond: #f5f7fa; }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: system-ui, "Segoe UI", sans-serif; background: var(--fond); color: #1f2937; }
  main { max-width: 820px; margin: 0 auto; padding: 32px 20px 60px; }
  h1 { margin: 0 0 4px; color: var(--bleu); font-size: 1.6rem; }
  .sous-titre { color: var(--gris); margin: 0 0 24px; font-size: .95rem; }
  .docs { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 24px; }
  .doc { background: #e8eef5; color: var(--bleu); padding: 4px 10px; border-radius: 999px; font-size: .8rem; }
  form { display: flex; gap: 8px; }
  input[type=text] { flex: 1; padding: 12px 14px; font-size: 1rem; border: 1px solid #cbd5e1; border-radius: 8px; }
  input[type=text]:focus { outline: 2px solid var(--bleu); border-color: transparent; }
  button { padding: 12px 20px; font-size: 1rem; background: var(--bleu); color: white; border: 0; border-radius: 8px; cursor: pointer; }
  button:disabled { opacity: .6; cursor: wait; }
  .carte { background: white; border-radius: 10px; padding: 20px 22px; margin-top: 24px; box-shadow: 0 1px 3px rgba(0,0,0,.08); }
  .question { color: var(--gris); font-size: .9rem; margin: 0 0 10px; }
  .reponse { line-height: 1.6; margin: 0; }
  .reponse p { margin: 0 0 10px; }
  .reponse ul, .reponse ol { margin: 0 0 10px; padding-left: 22px; }
  .reponse li { margin-bottom: 4px; }
  .erreur .reponse { white-space: pre-wrap; }
  .erreur { background: #fdecec; color: #9b1c1c; }
  h2 { font-size: 1rem; color: var(--bleu); margin: 28px 0 8px; }
  details { background: white; border-radius: 8px; margin-bottom: 8px; padding: 10px 14px; box-shadow: 0 1px 2px rgba(0,0,0,.06); }
  summary { cursor: pointer; font-weight: 600; font-size: .9rem; }
  .score { color: var(--gris); font-weight: normal; }
  details p { white-space: pre-wrap; font-size: .85rem; color: #374151; margin: 10px 0 0; }
</style>
</head>
<body>
<main>
  <h1>Assistant documentaire</h1>
  <p class="sous-titre">Réponses tirées uniquement de vos documents, avec les sources ({{ nb_morceaux }} passages indexés).</p>
  <div class="docs">{% for d in documents %}<span class="doc">{{ d }}</span>{% endfor %}</div>

  <form method="post" onsubmit="this.querySelector('button').disabled=true; this.querySelector('button').textContent='Recherche...';">
    <input type="text" name="question" value="{{ question or '' }}" placeholder="Posez votre question..." autofocus required>
    <button type="submit">Demander</button>
  </form>

  {% if erreur %}
    <div class="carte erreur"><p class="reponse">Erreur : {{ erreur }}</p></div>
  {% endif %}

  {% if reponse %}
    <div class="carte">
      <p class="question">{{ question }}</p>
      <div class="reponse">{{ reponse_html|safe }}</div>
    </div>

    <h2>Passages utilisés</h2>
    {% for m in extraits %}
      <details>
        <summary>{{ m.source }}, page {{ m.page }}
          <span class="score">· sens {{ "%.2f"|format(m.cosinus) }}{% if m.bonus %} · mots-clés +{{ "%.2f"|format(m.bonus) }}{% endif %}</span></summary>
        <p>{{ m.texte }}</p>
      </details>
    {% endfor %}
  {% endif %}
</main>
</body>
</html>
"""


def markdown_en_html(texte):
    """Convertit la réponse Markdown en HTML.
    Ajoute une ligne vide avant une liste collée à un titre, sinon Markdown ne la reconnaît pas."""
    lignes, precedente = [], ""
    for ligne in html.escape(texte, quote=False).splitlines():
        est_liste = re.match(r"\s*([-*]|\d+\.)\s", ligne)
        avant_liste = re.match(r"\s*([-*]|\d+\.)\s", precedente)
        if est_liste and precedente.strip() and not avant_liste:
            lignes.append("")
        lignes.append(ligne)
        precedente = ligne
    return markdown.markdown("\n".join(lignes), extensions=["sane_lists"])


@app.route("/", methods=["GET", "POST"])
def accueil():
    question = reponse = erreur = None
    extraits = []

    if request.method == "POST":
        question = request.form.get("question", "").strip()
        if question:
            try:
                vecteur = embeddings.embed_query(question)
                extraits = rag.rechercher(index, vecteur, question)  # chaque extrait a son "score"
                reponse = chaine.invoke({
                    "contexte": rag.formater(extraits),
                    "question": question,
                }).content
            except Exception as e:  # on affiche l'erreur dans la page au lieu de planter
                erreur = str(e)

    # Markdown du modèle (gras, listes) -> HTML. On échappe d'abord le HTML éventuel
    # pour que seul le Markdown soit interprété.
    reponse_html = markdown_en_html(reponse) if reponse else ""

    return render_template_string(
        PAGE,
        question=question,
        reponse=reponse,
        reponse_html=reponse_html,
        extraits=extraits,
        erreur=erreur,
        documents=documents,
        nb_morceaux=len(index),
    )


if __name__ == "__main__":
    print("Ouvre http://127.0.0.1:5000 dans ton navigateur (Ctrl + C pour arrêter).")
    app.run(debug=False)