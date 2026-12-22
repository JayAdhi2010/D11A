import os
import re
import certifi
import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_experimental.graph_transformers import LLMGraphTransformer
from langchain_neo4j import GraphCypherQAChain, Neo4jGraph
from langchain_openai import ChatOpenAI

load_dotenv(override=True)

URL = (
    "https://agritech.tnau.ac.in/agricultural_engineering/"
    "agriengg_govt_schemes.html#scheme1"
)

SCHEME_PATTERN = re.compile(
    r"(?im)^(?:SCHEME\s*(?:NO\.?|#)?\s*\d+|Scheme\s*(?:No\.?|#)?\s*\d+)\b"
)


def clean_env(name: str) -> str:
  return (os.getenv(name) or "").strip("'\" \n\r\t")


def fetch_and_clean_page(url: str) -> str:
  headers = {"User-Agent": "Mozilla/5.0 (compatible; TNAU-KG-RAG/1.0)"}
  resp = requests.get(url, headers=headers, timeout=30, verify=certifi.where())
  resp.raise_for_status()

  soup = BeautifulSoup(resp.text, "html.parser")
  for tag in soup(["script", "style", "noscript"]):
    tag.decompose()

  text = soup.get_text("\n")
  lines = [re.sub(r"\s+", " ", line).strip() for line in text.splitlines()]
  return "\n".join(line for line in lines if line)


def split_all_schemes(text: str) -> list[Document]:
  matches = list(SCHEME_PATTERN.finditer(text))
  if not matches:
    return [Document(page_content=text, metadata={"source": URL})]

  docs: list[Document] = []
  for idx, match in enumerate(matches):
    start = match.start()
    end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
    chunk = text[start:end].strip()
    if len(chunk) >= 40:
      docs.append(
          Document(
              page_content=chunk,
              metadata={"source": URL, "scheme_index": idx + 1},
          )
      )
  return docs


def _sanitize_label(label: str) -> str:
  cleaned = re.sub(r"[^A-Za-z0-9_]", "_", label or "Entity")
  return cleaned if cleaned and cleaned[0].isalpha() else f"N_{cleaned}"


def _sanitize_rel_type(rel_type: str) -> str:
  cleaned = re.sub(r"[^A-Za-z0-9_]", "_", (rel_type or "RELATED_TO").upper())
  return cleaned if cleaned and cleaned[0].isalpha() else f"R_{cleaned}"


def write_graph_documents_no_apoc(
    graph: Neo4jGraph,
    graph_documents,
    base_entity_label: bool = True,
) -> None:
  for gdoc in graph_documents:
    nodes_by_label: dict[str, list[dict]] = {}
    for node in gdoc.nodes:
      primary_label = _sanitize_label(node.type)
      props = dict(node.properties or {})
      props.setdefault("name", str(node.id))
      nodes_by_label.setdefault(primary_label, []).append({
          "id": str(node.id),
          "props": props,
      })

    for label, rows in nodes_by_label.items():
      cypher = (
          "UNWIND $rows AS row\n"
          "MERGE (n {id: row.id})\n"
          + ("SET n:__Entity__\n" if base_entity_label else "")
          + f"SET n:`{label}`\n"
          "SET n += row.props"
      )
      graph.query(cypher, params={"rows": rows})

    rels_by_type: dict[str, list[dict]] = {}
    for rel in gdoc.relationships:
      rel_type = _sanitize_rel_type(rel.type)
      rels_by_type.setdefault(rel_type, []).append({
          "source_id": str(rel.source.id),
          "target_id": str(rel.target.id),
          "props": dict(rel.properties or {}),
      })

    for rel_type, rows in rels_by_type.items():
      cypher = (
          "UNWIND $rows AS row\n"
          "MATCH (s {id: row.source_id}), (t {id: row.target_id})\n"
          f"MERGE (s)-[r:`{rel_type}`]->(t)\n"
          "SET r += row.props"
      )
      graph.query(cypher, params={"rows": rows})


def populate_schema_without_apoc(graph: Neo4jGraph) -> None:
  labels = [
      row["label"]
      for row in graph.query("CALL db.labels() YIELD label RETURN label")
  ]
  rel_types = [
      row["relationshipType"]
      for row in graph.query(
          "CALL db.relationshipTypes() YIELD relationshipType RETURN"
          " relationshipType"
      )
  ]
  graph.schema = (
      f"Node labels: {', '.join(labels)}\n"
      f"Relationship types: {', '.join(rel_types)}"
  )


def build_aura_graph(docs: list[Document]) -> Neo4jGraph:
  graph = Neo4jGraph(
      url=clean_env("NEO4J_URI"),
      username=clean_env("NEO4J_USERNAME"),
      password=clean_env("NEO4J_PASSWORD"),
      database=clean_env("NEO4J_DATABASE") or "neo4j",
      refresh_schema=False,
      enhanced_schema=False,
  )

  extractor_llm = ChatOpenAI(
      model="gpt-4o-mini",
      api_key=clean_env("OPENAI_API_KEY"),
      temperature=0,
  )

  transformer = LLMGraphTransformer(
      llm=extractor_llm,
      allowed_nodes=[
          "Scheme",
          "Department",
          "District",
          "Subsidy",
          "Eligibility",
          "Officer",
          "Activity",
      ],
      allowed_relationships=[
          "ADMINISTERED_BY",
          "COVERS_DISTRICT",
          "OFFERS_SUBSIDY",
          "HAS_ELIGIBILITY",
          "INCLUDES_ACTIVITY",
          "MANAGED_BY",
      ],
  )

  graph_documents = transformer.convert_to_graph_documents(docs)
  print(
      f"Extracted {len(graph_documents)} graph docs; "
      f"nodes={sum(len(d.nodes) for d in graph_documents)}, "
      f"rels={sum(len(d.relationships) for d in graph_documents)}",
      flush=True,
  )
  write_graph_documents_no_apoc(graph, graph_documents, base_entity_label=True)
  populate_schema_without_apoc(graph)
  return graph


def answer_question(graph: Neo4jGraph, question: str) -> str:
  qa_llm = ChatOpenAI(
      model="gpt-6-luna",
      api_key=clean_env("OPENAI_API_KEY"),
      temperature=1,
  )

  cypher_prompt = ChatPromptTemplate.from_template(
      "Given the Neo4j schema below, write a read-only Cypher query to answer "
      "the question. Return only the Cypher query without markdown fences.\n"
      "Schema:\n{schema}\n\nQuestion: {question}"
  )

  chain = GraphCypherQAChain.from_llm(
      llm=qa_llm,
      graph=graph,
      cypher_prompt=cypher_prompt,
      verbose=True,
      allow_dangerous_requests=True,
  )
  result = chain.invoke({"query": question})
  return result["result"]


def main() -> None:
  if not clean_env("OPENAI_API_KEY"):
    raise RuntimeError("Missing OPENAI_API_KEY in .env")

  raw_text = fetch_and_clean_page(URL)
  docs = split_all_schemes(raw_text)
  print(f"Prepared {len(docs)} scheme chunks from TNAU page.", flush=True)

  graph = build_aura_graph(docs)
  print("Uploaded nodes and relationships to Neo4j AuraDB.", flush=True)

  question = (
      "Which schemes cover soil and water conservation or subsidies, "
      "and which districts or officers are linked to them?"
  )
  print("Answer:", answer_question(graph, question), flush=True)


if __name__ == "__main__":
  main()
