from __future__ import annotations

import re

TAXONOMIES: dict[str, tuple[str, ...]] = {
    "math": (
        "Algebra",
        "Geometry and Topology",
        "Analysis",
        "Number Theory",
        "Probability and Statistics",
        "Discrete Mathematics and Combinatorics",
        "Logic",
    ),
    "general": (
        "Logic and Reasoning",
        "Mathematical Ability",
        "Programming and Software Development",
        "Natural Language Processing and Understanding",
        "Information Processing and Integration",
        "Problem Solving and Support",
        "Data Science and Analytics",
        "Creativity and Design",
        "STEM Knowledge",
        "Humanities, History, Philosophy, and Sociology Knowledge",
        "Open Knowledge Q&A",
        "Life Knowledge and Skills",
        "Education and Consulting",
        "Linguistic Knowledge, Multilingual and Multicultural Understanding",
        "Medical, Pharmaceutical, and Health Knowledge",
        "Communication and Social Media",
        "Task Generation",
        "Literary Creation and Artistic Knowledge",
        "Analysis and Research",
        "Project and Task Management",
        "Financial, Economic, and Business Knowledge",
        "Psychological Knowledge",
        "Open Task Completion",
    ),
    "science": (
        "Molecular Biology",
        "Genetics",
        "Other Biology",
        "Quantum Mechanics",
        "High-Energy Particle Physics",
        "Physics (general)",
        "Astrophysics",
        "Electromagnetism and Photonics",
        "Relativistic Mechanics",
        "Statistical Mechanics",
        "Condensed Matter Physics",
        "Optics and Acoustics",
        "Organic Chemistry",
        "Chemistry (general)",
        "Inorganic Chemistry",
        "Analytical Chemistry",
        "Physical Chemistry",
        "Others",
    ),
    "code": (
        "Array",
        "String",
        "Hash Table",
        "Dynamic Programming",
        "Math",
        "Sorting",
        "Greedy",
        "Depth-First Search (DFS)",
        "Binary Search",
        "Matrix",
        "Bit Manipulation",
        "Breadth-First Search (BFS)",
        "Two Pointers",
        "Tree",
        "Prefix Sum",
        "Heap (Priority Queue)",
        "Simulation",
        "Stack",
        "Counting",
        "Graph",
        "Sliding Window",
        "Backtracking",
        "Enumeration",
        "Union Find",
        "Monotonic Stack",
        "Number Theory",
        "Linked List",
        "Bitmask",
        "Divide and Conquer",
        "Trie",
        "Memoization",
        "Ordered Set",
        "Recursion",
    ),
}

ALIASES = {
    "medical pharmaceutical and health knowledge": "Medical, Pharmaceutical, and Health Knowledge",
    "financial economic and business knowledge": "Financial, Economic, and Business Knowledge",
    "depth first search": "Depth-First Search (DFS)",
    "dfs": "Depth-First Search (DFS)",
    "breadth first search": "Breadth-First Search (BFS)",
    "bfs": "Breadth-First Search (BFS)",
    "heap": "Heap (Priority Queue)",
    "priority queue": "Heap (Priority Queue)",
}

BOXED_RE = re.compile(r"\\boxed\{([^{}]*)\}")


def normalize_label_text(value: str) -> str:
    value = value.strip().lower().replace("&", " and ")
    value = re.sub(r"[^a-z0-9]+", " ", value)
    return " ".join(value.split())


def parse_classification(value: str, domain: str) -> str:
    if domain not in TAXONOMIES:
        raise ValueError(f"Unsupported domain: {domain}")
    boxed = BOXED_RE.findall(value)
    candidate = boxed[-1] if boxed else value
    normalized = normalize_label_text(candidate)

    exact = {normalize_label_text(label): label for label in TAXONOMIES[domain]}
    if normalized in exact:
        return exact[normalized]
    alias = ALIASES.get(normalized)
    if alias in TAXONOMIES[domain]:
        return alias
    return "Unknown"


def classification_prompt(problem: str, domain: str) -> str:
    if domain not in TAXONOMIES:
        raise ValueError(f"Unsupported domain: {domain}")
    labels = "\n".join(f"{index}. {label}" for index, label in enumerate(TAXONOMIES[domain], 1))
    return (
        "Assign the question to exactly one category from the list below.\n"
        f"{labels}\n\n"
        "Return only the category name inside \\boxed{}. Do not explain the decision.\n\n"
        f"Question:\n{problem}"
    )

