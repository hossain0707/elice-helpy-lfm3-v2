from .knowledge import KNOWLEDGE_BASE
import ast

import hashlib

import json

import math

import operator

import re

from collections import Counter

FACTORS = {"g": ("mass", 1), "kg": ("mass", 1000), "cm": ("length", 1), "m": ("length", 100)}

def bounded_number(value):
    if type(value) not in (int, float) or not math.isfinite(value) or abs(value) > 1e12:
        raise ValueError("Expected a finite number with absolute value <= 1e12")
    return value

def calculate(expression):
    if not isinstance(expression, str) or not expression.strip() or len(expression) > 200:
        raise ValueError("Expression must contain 1-200 characters")
    tree = ast.parse(expression, mode="eval")
    if sum(1 for _ in ast.walk(tree)) > 100:
        raise ValueError("Expression AST is too large")
    def visit(node):
        if isinstance(node, ast.Expression): return visit(node.body)
        if isinstance(node, ast.Constant): return bounded_number(node.value)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            return bounded_number((1 if isinstance(node.op, ast.UAdd) else -1) * visit(node.operand))
        if isinstance(node, ast.BinOp) and type(node.op) in OPS:
            return bounded_number(OPS[type(node.op)](visit(node.left), visit(node.right)))
        raise ValueError("Only numeric constants, parentheses and + - * / are supported")
    return {"expression": expression, "value": visit(tree)}

def convert_units(value, from_unit, to_unit):
    bounded_number(value)
    if from_unit not in FACTORS or to_unit not in FACTORS:
        raise ValueError("Supported units: g, kg, cm, m")
    source, target = FACTORS[from_unit], FACTORS[to_unit]
    if source[0] != target[0]: raise ValueError("Incompatible dimensions")
    # Keep the training observation contract: 'value' is the converted result.
    return {"value": bounded_number(value * source[1] / target[1]), "from_unit": from_unit, "to_unit": to_unit}

def retrieval_terms(text):
    return [word for word in re.findall(r"[a-z0-9]+", text.casefold()) if word not in STOPWORDS]

def search_knowledge_base(query):
    if not isinstance(query, str) or not query.strip() or len(query) > 500:
        raise ValueError("Search query must contain 1-500 characters")
    terms = set(retrieval_terms(query)); scores = []
    # Deterministic TF-IDF weighted overlap, top 3 complete notes, no embeddings.
    docs = [Counter(retrieval_terms(note["title"] + " " + note["text"])) for note in KNOWLEDGE_BASE]
    for note, counts in zip(KNOWLEDGE_BASE, docs):
        score = sum((1 + math.log(counts[t])) * (1 + math.log((1 + len(docs)) / (1 + sum(t in d for d in docs)))) for t in terms if counts[t])
        if score > 0: scores.append((score, note))
    scores.sort(key=lambda item: (-item[0], item[1]["id"]))
    return [{**note, "retrieval_score": round(score, 6)} for score, note in scores[:3]]

TOOLS = {"calculator": calculate, "convert_units": convert_units, "search_knowledge_base": search_knowledge_base}

def execute_tool(name, arguments):
    try:
        if name not in TOOLS: raise ValueError("Unknown tool")
        return {"ok": True, "result": TOOLS[name](**arguments)}
    except (ValueError, TypeError, KeyError, ZeroDivisionError, SyntaxError, OverflowError, RecursionError) as exc:
        return {"ok": False, "error": type(exc).__name__ + ": " + str(exc)[:300]}

def knowledge_fingerprint():
    return hashlib.sha256(json.dumps(KNOWLEDGE_BASE, ensure_ascii=False, sort_keys=True).encode()).hexdigest()

OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}
STOPWORDS = set("a an the is are of to in on and or for with how what which why does do can be by from it its explain notes teaching search use".split())
