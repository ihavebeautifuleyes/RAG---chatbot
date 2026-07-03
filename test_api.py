import requests
import json
import time

BASE_URL = "http://localhost:8000"

TEST_CASES = [
    {
        "category": "Basic Python",
        "questions": [
            "How to read a CSV file in Python?",
            "What is the difference between a list and a tuple?",
            "How to handle exceptions in Python?",
        ]
    },
    {
        "category": "Data Structures",
        "questions": [
            "How to sort a dictionary by value?",
            "How to remove duplicates from a list?",
            "What is the difference between append and extend?",
        ]
    },
    {
        "category": "File Operations",
        "questions": [
            "How to write to a file in Python?",
            "How to read a JSON file?",
            "How to check if a file exists?",
        ]
    },
    {
        "category": "String Operations",
        "questions": [
            "How to reverse a string in Python?",
            "How to split a string by delimiter?",
            "How to format strings in Python?",
        ]
    },
    {
        "category": "Advanced Topics",
        "questions": [
            "What are decorators in Python?",
            "How do generators work in Python?",
            "What is the GIL in Python?",
        ]
    },
    {
        "category": "Follow-up (Conversation Memory)",
        "questions": [
            "How to create a class in Python?",
            "How do I add inheritance to it?",
            "Can you show me an example with multiple inheritance?",
        ]
    },
    {
        "category": "Edge Cases",
        "questions": [
            "python",
            "What is the meaning of life?",
            "How to build a nuclear reactor?",
        ]
    },
]


def test_health():
    print("=" * 60)
    print("HEALTH CHECK")
    print("=" * 60)

    try:
        resp = requests.get(f"{BASE_URL}/health", timeout=10)
        data = resp.json()
        print(f"Status: {resp.status_code}")
        print(f"Response: {json.dumps(data, indent=2)}")
        print(f"Result: PASS" if resp.status_code == 200 else f"Result: FAIL")
    except Exception as e:
        print(f"Result: FAIL - {e}")

    print()


def test_ask():
    print("=" * 60)
    print("ASK ENDPOINT TESTS")
    print("=" * 60)

    results = []
    total_time = 0

    for group in TEST_CASES:
        category = group["category"]
        print(f"\n--- {category} ---\n")

        session_id = category.lower().replace(" ", "_")

        for question in group["questions"]:
            print(f"Q: {question}")

            try:
                start = time.time()
                resp = requests.post(
                    f"{BASE_URL}/ask",
                    json={"question": question, "session_id": session_id},
                    timeout=120,
                )
                elapsed = time.time() - start
                total_time += elapsed

                if resp.status_code == 200:
                    data = resp.json()
                    answer = data["answer"]
                    sources = data["sources"]
                    api_time = data["response_time_ms"]

                    truncated = answer[:200] + "..." if len(answer) > 200 else answer
                    print(f"A: {truncated}")
                    print(f"Sources: {len(sources)}")
                    if sources:
                        print(f"Top source: {sources[0]['title']} (score: {sources[0]['relevance_score']})")
                    print(f"Time: {api_time}ms")

                    results.append({
                        "category": category,
                        "question": question,
                        "status": "PASS",
                        "answer_length": len(answer),
                        "sources_count": len(sources),
                        "response_time_ms": api_time,
                        "answer_preview": truncated,
                    })
                else:
                    print(f"FAIL: HTTP {resp.status_code} - {resp.text}")
                    results.append({
                        "category": category,
                        "question": question,
                        "status": "FAIL",
                        "error": resp.text,
                    })

            except Exception as e:
                print(f"FAIL: {e}")
                results.append({
                    "category": category,
                    "question": question,
                    "status": "ERROR",
                    "error": str(e),
                })

            print()

    print_summary(results, total_time)
    save_results(results)


def test_validation():
    print("=" * 60)
    print("VALIDATION TESTS")
    print("=" * 60)

    cases = [
        {"name": "Empty question", "payload": {"question": ""}, "expect": 422},
        {"name": "Too short", "payload": {"question": "ab"}, "expect": 422},
        {"name": "Missing field", "payload": {}, "expect": 422},
    ]

    for case in cases:
        print(f"\nTest: {case['name']}")
        try:
            resp = requests.post(f"{BASE_URL}/ask", json=case["payload"], timeout=10)
            status = "PASS" if resp.status_code == case["expect"] else "FAIL"
            print(f"Expected: {case['expect']}, Got: {resp.status_code} - {status}")
        except Exception as e:
            print(f"ERROR: {e}")

    print()


def test_reset():
    print("=" * 60)
    print("SESSION RESET TEST")
    print("=" * 60)

    try:
        resp = requests.post(f"{BASE_URL}/reset?session_id=test_session", timeout=10)
        print(f"Status: {resp.status_code}")
        print(f"Response: {resp.json()}")
        print(f"Result: PASS" if resp.status_code == 200 else "FAIL")
    except Exception as e:
        print(f"ERROR: {e}")

    print()


def print_summary(results, total_time):
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)

    passed = sum(1 for r in results if r["status"] == "PASS")
    failed = sum(1 for r in results if r["status"] == "FAIL")
    errors = sum(1 for r in results if r["status"] == "ERROR")

    print(f"Total tests: {len(results)}")
    print(f"Passed: {passed}")
    print(f"Failed: {failed}")
    print(f"Errors: {errors}")
    print(f"Total time: {total_time:.1f}s")

    if passed > 0:
        avg_time = sum(r.get("response_time_ms", 0) for r in results if r["status"] == "PASS") / passed
        avg_sources = sum(r.get("sources_count", 0) for r in results if r["status"] == "PASS") / passed
        print(f"Avg response time: {avg_time:.0f}ms")
        print(f"Avg sources per query: {avg_sources:.1f}")


def save_results(results):
    with open("test_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nDetailed results saved to test_results.json")


if __name__ == "__main__":
    test_health()
    test_validation()
    test_ask()
    test_reset()