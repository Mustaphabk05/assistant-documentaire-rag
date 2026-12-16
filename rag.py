"""
Assistant documentaire RAG minimal.
Pose des questions en français sur les PDF du dossier docs/.

- Embeddings : Google Gemini (en ligne, gratuit)  -> clé GOOGLE_API_KEY
- Modèle de réponse : Llama via Groq (gratuit)     -> clé GROQ_API_KEY
- Base vectorielle : un simple fichier index.json, recherche par similarité cosinus

Lancement : python rag.py
Si tu ajoutes ou changes des PDF, supprime index.json pour reconstruire l'index.
"""

import json
import math
import os
import re
import time
import unicodedata
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_groq import ChatGroq
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

load_dotenv()

# --- Réglages ---------------------------------------------------------------
DOSSIER_DOCS = "docs"
FICHIER_INDEX = "index.json"
# Modèle d'embeddings de Google. S'il est renommé, voir :
# https://ai.google.dev/gemini-api/docs/embeddings
MODELE_EMBEDDINGS = "models/gemini-embedding-001"
# Modèle de réponse chez Groq. S'il est renommé, voir :
# https://console.groq.com/docs/models
MODELE_LLM = "openai/gpt-oss-120b"
NB_EXTRAITS = 6          # nombre de morceaux envoyés au LLM pour chaque question
POIDS_MOTS_CLES = 0.2    # bonus de score quand les mots de la question sont dans le passage
TAILLE_MORCEAU = 800     # en caractères
CHEVAUCHEMENT = 150      # pour ne pas couper une idée en deux
TAILLE_LOT = 80          # morceaux envoyés à Google en une fois (limite gratuite : 100/min)
PAUSE_SECONDES = 65      # pause entre deux lots


PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "Tu réponds en français, uniquement à partir des extraits fournis. "
        "Si la réponse n'est pas dans les extraits, dis clairement que tu ne sais pas. "
        "N'invente rien. Reformule avec tes mots, sans recopier les extraits entre guillemets, "
        "et indique seulement la source à la fin de chaque idée sous la forme (fichier, p. X). "
        "Mise en forme en Markdown : une courte définition en une ou deux phrases avec le terme clé en gras, "
        "puis les points importants en liste à puces. S'il y a des exemples, ajoute une ligne "
        "**Exemples courants** : suivie d'une liste à puces.",
    ),
    ("human", "Extraits :\n{contexte}\n\nQuestion : {question}"),
])


# --- 1. Préparation : lire, découper, vectoriser --------------------------------
def lire_pdfs():
    pages = []
    for chemin in sorted(Path(DOSSIER_DOCS).glob("*.pdf")):
        for numero, page in enumerate(PdfReader(chemin).pages, start=1):
            texte = page.extract_text() or ""
            if texte.strip():
                pages.append(Document(
                    page_content=texte,
                    metadata={"source": chemin.name, "page": numero},
                ))
    return pages


def construire_index(embeddings):
    print("Lecture des PDF...")
    pages = lire_pdfs()
    if not pages:
        raise SystemExit(
            f"Aucun texte trouvé dans '{DOSSIER_DOCS}/'. "
            "Vérifie le nom du dossier et que les PDF ne sont pas des scans."
        )

    decoupeur = RecursiveCharacterTextSplitter(
        chunk_size=TAILLE_MORCEAU, chunk_overlap=CHEVAUCHEMENT
    )
    morceaux = decoupeur.split_documents(pages)
    print(f"{len(pages)} pages découpées en {len(morceaux)} morceaux. Calcul des embeddings...")

    # La version gratuite de Google accepte 100 embeddings par minute :
    # on envoie par lots de TAILLE_LOT, avec une pause entre deux lots.
    textes = [m.page_content for m in morceaux]
    vecteurs = []
    for debut in range(0, len(textes), TAILLE_LOT):
        if debut:
            print("Pause d'une minute (limite de la version gratuite de Google)...")
            time.sleep(PAUSE_SECONDES)
        vecteurs += embeddings.embed_documents(textes[debut:debut + TAILLE_LOT])
        print(f"  {len(vecteurs)}/{len(textes)} morceaux vectorisés")
    index = [
        {"texte": m.page_content, **m.metadata, "vecteur": v}
        for m, v in zip(morceaux, vecteurs)
    ]
    Path(FICHIER_INDEX).write_text(json.dumps(index, ensure_ascii=False), encoding="utf-8")
    print(f"Index enregistré dans {FICHIER_INDEX}.")
    return index


def charger_index(embeddings):
    if Path(FICHIER_INDEX).exists():
        print("Index existant chargé.")
        return json.loads(Path(FICHIER_INDEX).read_text(encoding="utf-8"))
    return construire_index(embeddings)


# --- 2. Recherche hybride : sens (cosinus) + mots-clés ----------------------------
MOTS_VIDES = {
    "les", "des", "une", "est", "que", "qui", "quoi", "quel", "quelle", "quels",
    "quelles", "dans", "pour", "par", "sur", "avec", "sans", "aux", "ces", "ses",
    "son", "sont", "elle", "il", "ils", "elles", "comment", "pourquoi", "cest",
    "explique", "expliquer", "definition", "definir", "donne", "moi", "the",
}


def mots_cles(texte):
    """Minuscules, sans accents, sans mots vides : 'C'est quoi la loi de Pareto ?' -> {'loi', 'pareto'}."""
    sans_accents = unicodedata.normalize("NFD", texte.lower())
    sans_accents = "".join(c for c in sans_accents if unicodedata.category(c) != "Mn")
    sans_accents = sans_accents.replace("'", "").replace("’", "")
    return {m for m in re.findall(r"[a-z0-9]+", sans_accents) if len(m) >= 3 and m not in MOTS_VIDES}


def similarite_cosinus(a, b):
    produit = sum(x * y for x, y in zip(a, b))
    normes = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return produit / normes if normes else 0.0


def rechercher(index, vecteur_question, question="", k=NB_EXTRAITS):
    """Classe les morceaux par score = similarité cosinus + bonus si les mots-clés de la question y figurent."""
    mots_question = mots_cles(question)
    resultats = []
    for m in index:
        cosinus = similarite_cosinus(vecteur_question, m["vecteur"])
        bonus = 0.0
        if mots_question:
            communs = mots_question & mots_cles(m["texte"])
            bonus = POIDS_MOTS_CLES * len(communs) / len(mots_question)
        resultats.append({**m, "cosinus": cosinus, "bonus": bonus, "score": cosinus + bonus})
    resultats.sort(key=lambda m: m["score"], reverse=True)
    return resultats[:k]


def formater(extraits):
    return "\n\n".join(
        f"Source : {m['source']}, p. {m['page']}\n{m['texte']}" for m in extraits
    )


# --- 3. Génération : le LLM répond à partir des extraits ------------------------
def main():
    for cle in ("GOOGLE_API_KEY", "GROQ_API_KEY"):
        if not os.getenv(cle):
            raise SystemExit(f"Clé {cle} introuvable dans le fichier .env.")

    embeddings = GoogleGenerativeAIEmbeddings(model=MODELE_EMBEDDINGS)
    index = charger_index(embeddings)

    llm = ChatGroq(model=MODELE_LLM, temperature=0)
    chaine = PROMPT | llm

    print("\nPrêt. Pose ta question (tape 'q' pour quitter).")
    while True:
        question = input("\n> ").strip()
        if question.lower() in {"q", "quit", "exit"}:
            break
        if not question:
            continue

        extraits = rechercher(index, embeddings.embed_query(question), question)
        reponse = chaine.invoke({"contexte": formater(extraits), "question": question})

        print("\n" + reponse.content)
        sources = dict.fromkeys(f"{m['source']}, p. {m['page']}" for m in extraits)
        print("\nSources : " + " | ".join(sources))


if __name__ == "__main__":
    main()