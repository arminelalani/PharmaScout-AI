
import asyncio
import time


async def main():

    semaphore = asyncio.Semaphore(3)

    active = 0
    peak_active = 0

    async def process_paper(pmid):

        nonlocal active, peak_active

        async with semaphore:

            active += 1

            peak_active = max(
                peak_active, active
            )

            print(f"Started: {pmid} | Active: {active}")

            try:

                await asyncio.sleep(1)

                return {
                    "pmid": pmid,
                    "status": "completed"
                }

            finally:

                active -= 1

                print(f"Finished: {pmid}")

    papers = ["1", "2", "3", "4", "5", "6"]

    start = time.perf_counter()

    results = await asyncio.gather(
        *[
            process_paper(pmid)
            for pmid in papers
        ]
    )

    runtime = time.perf_counter() - start

    assert len(results) == 6

    print("All papers processed: PASSED")

    assert peak_active == 3

    print("Concurrency limit: PASSED")

    assert [
        item["pmid"] for item in results
    ] == papers

    print("Result ordering: PASSED")

    assert active == 0

    print("Resource cleanup: PASSED")

    print("\n===== RESULTS =====")

    print("Papers:", len(results))

    print("Peak concurrency:", peak_active)

    print(f"Runtime: {runtime:.2f} seconds")

    print("\nAll concurrency tests passed.")


if __name__ == "__main__":

    asyncio.run(main())
