# Open test questions

Questions here do not block other test work. Resolved expectations are recorded in `TEST_COVERAGE_NOTES.md`.

1. `safep/processing.py:445`: `u_nk_from_DF` shifts backward energy values by one sample before dropping rows with missing energies. Which NAMD output convention requires that shift, and should it apply when forward and backward records have matching step numbers?
2. `safep/RFEP_analysis.py:118`: `read_and_sanitize_TI_data` removes two initial rows after filtering equilibration, while its comment describes removing the first samples of each window. Which exact samples should be discarded at equilibration and at subsequent stage boundaries?
3. `safep/processing.py:208`: `do_convergence` documents `tau` as an error scaling factor but never applies it. Should returned uncertainties be scaled by `tau`, and if so how?
4. `safep/processing.py:373`: For small bootstrap samples, which empirical percentile convention and interpolation method should confidence intervals use? The confirmed 95% coverage alone does not determine these details.
5. `safep/processing.py:23`: What should the `affix` returned by `batch_process` represent? The function expects an affix from `read_and_process`, but that function returns only the energy table.
6. `safep/TI.py:121`: Is a harmonic wall located at coordinate zero valid? The current truth-value check treats zero as an absent wall.
7. `safep/RFEP_analysis.py:69`: May `get_precomputed_gradients` modify its input trajectory when it replaces a missing endpoint gradient, or should the input remain unchanged?
