# Git history provenance

The 2026-12-27 history cleanup unified four owner-authored commits' email fields and removed the exact third-party Willow creator-film file from 25 historical snapshots. All 180 original commits retain their messages, author names, dates and parent structure; 155 trees are identical and the other 25 differ only by that film removal. The current project tree was identical before and after the cleanup. Existing model assets, role source code and independent research results remain intact.

On December 28, the repository became `realTaki/animake`, and the character workspaces moved from `scratch/<role>/` to `tasks/<role>/` in a normal descendant commit. Frozen historical receipts retain their recorded `realTaki/Animaker` repository name and `scratch/` source paths at their original commits; the corresponding live input files now sit under `tasks/`, with identical media bytes. Active entry points and manifests use today’s path. The original capture/experiment receipts keep their recorded source IDs and checksums. The following identity map resolves references in those records to the corresponding commit on main. “Film removed” means only the excluded creator-film path differs in that tree. It does not describe the separately generated Gemini turntable, which remains a modeling reference. The original creator's design-inspiration source URL and checksums remain in [Willow provenance](../tasks/willow/inputs/README.md).

| Original recorded commit | Reachable successor | Tree relation |
|---|---|---|
| `064edb64f6d8f6f9dde7b556e76d79e12bdba5d3` | `4d9a5110255e1735de4da9722ffa0b7321639d95` | Film removed |
| `2e48e87319bbf8bf105533932a84da05d6925298` | `20d6cf786d335e4a4e941bce52cc2ac13e6b61cd` | Film removed |
| `34bc733624ee2ced96d3b871670750991458a52e` | `c3849326089af870c80eae3b477a0fbc19358924` | Identical |
| `3b75749e85d4590aa462dfda6870da3239293b0b` | `7dfbc495f70c5622e9a3292e978eb13bdf5e2a86` | Identical |
| `4a0221b8d846a643332c5c63127ed72f6aafc5f5` | `eeceb2bff8ba9c2aaea9e368613cbf5dce4d237e` | Film removed |
| `4b514a76ceb2c42eebe8d39e36e0122d86faacd5` | `17513dd09e641367846e553b0c83f228ba008cab` | Identical |
| `52102f852c6b36d0e5d3754a4ca92ca1c7e80f1c` | `28a1614db2a3acaad10d0067af39570b061af1a6` | Film removed |
| `7d66a382cdc9afe1d70db738b735808ad66727a8` | `844537312513923bf3d70aeddf5a40c555078098` | Identical |
| `86bcd6867034ca76678cfe8dcd93c88dc806ff89` | `8a6d2738085e32a52b145c35bbcd20067a726668` | Film removed |
| `891d7814462ff2e76bd3c1c2cf90c91f9ce1b599` | `46713bbca54bef691ad5a2282f0e9717eb98d4f4` | Film removed |
| `8fd4d3e2be1bab48ae82166d083803287e909177` | `d74748c0ee2c2d6551b7e9ba66fc2fdf38b24e66` | Identical |
| `b045dd4e31dbe426ddd3ea150dd6a46a9c59894d` | `365292ac0e78a3003df14cad8e688e5da9182eaa` | Film removed |
| `bf5af31a839a4480fc44c46465659479999f9aa0` | `80a610fa98bf42a637a66bcf7f572ef63d770e76` | Film removed |
| `ccbd1281ed0256f0b9861b91cf416d9182b45206` | `86bbbda07e9ca0bafa8cbe2fe33eba1edf58415c` | Identical |
| `d4f192e83d7f6b9ae3bd5bd17bebf45501b78f87` | `37d3c057b1b4631f5b315d64219fb7363e319c39` | Identical |
| `eddf0b159dbad0dc18681c24f4c8196acbe8e128` | `19d4f2c6f67cb0b16e7dafa8ca2a27e18d5b3902` | Identical |
| `f20f5e76f2773c3664d7683e5204dc8c54f28e22` | `34d68137c3a5b9ff3ea141a3be26b21eb6351444` | Identical |
| `f6f4c2dd4283faa0ddb385e2614fb64d1cc38c46` | `227ba2cb1816441eeb20685aabda415f2959df81` | Film removed |
