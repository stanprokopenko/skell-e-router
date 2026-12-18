"""Manual live check for Gemini search grounding through the LiteLLM route."""


def main():
    from skell_e_router import ask_ai

    try:
        result = ask_ai(
            "gemini-3.1-pro-preview",
            "What is the latest news on Trump?",
            direct_sdk=False,
            rich_response=True,
            web_search_options={"search_context_size": "high"},
        )
    except Exception:
        print("Gemini search request failed.")
        return 1

    if not result.grounding_metadata:
        print("Gemini returned no grounding metadata.")
        return 1
    print("Gemini returned search grounding metadata.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
