# Publishing reference releases

Private repository: psalmprax/axiom-gtc. Stable master, integration stage, one active feature/reference-foundation. The source import is complete. For historical import procedure and evidence see [dev12 snapshot](https://github.com/psalmprax/axiom-gtc/blob/812b695b44f5a56e9e83a595bccb9901f60e7b3c/docs/PUBLISHING.md). Do not rerun the old archive import script on a current checkout.

Use incremental commits, exact-head CI and the [G0 release gate](G0_RELEASE_GATE.md). Promote through stage to master without force; preserve history. Historical logs remain in Git. For compatible changes keep ABI 10; batch breaking changes into a separately documented release. No public licensing decision has been made.
