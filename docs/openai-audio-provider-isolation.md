For developers reviewing round 2 at 79f98cd, range ba27281..79f98cd. Code is at f5853ab.

NOT CLEAR at 79f98cd. The original bare-name Azure case is fixed. Two blockers remain, including a new rollback regression. The checks below use real LiteLLM conversion and registration without provider calls.

1. HIGH. OpenAI's new bare entry still changes Azure's behavior. See skell_e_router/openai_responses.py:239-247.

Register only azure/gpt-6.3-astra with provider azure, mode responses, input and output prices, and no supports_audio_input field. Azure's real conversion initially drops the clip. Build the OpenAI audio request. The router adds the bare gpt-6.3-astra entry and OpenAI retains the clip. Azure's next conversion now retains the clip too. Its own row is unchanged.

I reproduced this on 1.106.6 and 1.114.2. LiteLLM falls back to the bare row when the provider-specific capability is unset. Checking which rows changed cannot detect this effect. The prefixed Azure test currently sets an explicit false and misses it. Add the unset case and assert the actual Azure conversion stays unchanged. This does not happen on main, which makes no capability registration.

2. HIGH. Undo can erase a concurrent deployment or newly loaded prices. See skell_e_router/openai_responses.py:252-263 and :180-190.

I reproduced two cases on both 1.106.6 and 1.114.2.

- An initially unlisted OpenAI audio request writes its entry. Before the second snapshot, a second thread calls LiteLLM's public register_model to add azure/review-invoice-v2, with $5 input and $9 output per million tokens. The snapshot difference includes that unrelated row. The ownership check fails, the router refuses the OpenAI request, and undo deletes both entries. The Azure deployment and its prices are gone.
- After OpenAI's registration finishes, publish a replacement list through adopt_model_cost_map before conversion two. Its Astra row has those same prices and audio disabled. Conversion drops the clip. Undo then removes the newly published priced row because it was absent from the original snapshot. With an existing row, the same code can restore old fields over newer ones.

The router lock covers its own registration attempts. Host registration and LiteLLM list replacement do not acquire it. The 16-row limit cannot establish ownership, and it runs before the second conversion. These deletion paths were added in this round. The router's authoritative Astra price remains separate, but other LiteLLM callers lose their pricing or deployment metadata.

Keep the capability decision local to the request if possible. That removes the shared write and its cleanup problem. If registration remains, rollback must track the specific table and changes this operation owns, compare the current values before restoring them, and preserve unrelated or newer updates. Add both overlap cases to the tests.

3. Medium. Exceptions bypass undo. See skell_e_router/openai_responses.py:247 and :291-293.

Fault injection after the real register_model write leaves a previously providerless row changed to provider openai with audio enabled. An exception during conversion two also leaves a newly added entry behind. Both happened on both newer versions. These are injected failure checks, not evidence that an ordinary valid request raises there. The code has no exception cleanup around either region, so the claimed restoration guarantee does not hold. Cleanup must cover failures without undoing another thread's changes.

4. Medium. Undo leaves provider listings changed. See skell_e_router/openai_responses.py:247 and :180-194.

After the concurrent-registration refusal, the Astra row was absent but the name remained in open_ai_chat_completion_models on both versions. On 1.114.2 it also remained in model_list and model_list_set. persist_across_reloads=False does not suppress those additions. The name remains in provider and wildcard lists after a refused request. The tests restore model_cost only. 1.114.2 offers add_to_provider_model_sets=False. This side effect was already present at ba27281, but main has no registration and does not add these names.

5. Low. The list wait still permits an unfinished refresh after its deadline. See tests/conftest.py:38-46.

The new thread check closes the normal startup gap. Once 120 seconds passes, however, the final condition checks only the reported source. With source remote and the refresh thread still alive, pytest starts. I executed the actual function with a controlled clock and thread list and observed no pytest.exit call. Require the thread to have finished at the deadline too. This continues the earlier test-harness gap and is not a separate merge blocker.

The earlier Medium concerning a list change during conversion one is fixed by the unconditional capability recheck and one rebuild. The old fixture replay leak is addressed by persist_across_reloads=False and the new replay test. The provider-list residue in finding 4 is separate.

The changed expectation in test_pre_send_error_reaches_caller_unwrapped_and_unretried is justified for the intended recovery. A successful recheck causes a second local conversion. It does not retry provider transport. The failing test still captures zero provider requests and the same INVALID_INPUT error. Text requests still convert once. The exception cleanup issue is covered by finding 3.

Evidence lives in .agent-scratch/2026-12-22-audio-provider-review. overlap.py and overlap-*.log cover concurrent registration, replacement during rebuild, injected exceptions, provider-list residue and the original Azure case. provider-fallback.py and its logs cover finding 1. wait-deadline.py executes the actual pytest hook with controlled time and thread state.

Three blind reviewers examined separate parts of the change. I verified their findings with the checks above. No third review round was started. The new rollback HIGH came from this round's fix.

I reran tests/test_audio_litellm_model_list.py and tests/test_openai_audio.py in sequence on 1.100.1, 1.106.6 and 1.114.2, each on the local and remote lists. All six runs passed 144 tests each. The existing tests pass despite the failures reproduced above. I inspected the builder's matrix-run4.log, which records 2,056 full-suite passes in each combination. I did not independently rerun that full suite in round 2.

The review branch changes only this note. The builder's branch and main remain unchanged. Paid API spend was $0.
