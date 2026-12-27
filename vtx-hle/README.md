<!--
# SPDX-FileCopyrightText: Copyright 2026 FUKKO contributors
# SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
# SPDX-License-Identifier: GPL-3.0-or-later
-->

# VTX-HLE prerequisites

Lichii is preparing support for a renderer that translates Switch 2 NVN calls into Vulkan
commands. These shared changes do not enable that renderer. There is no new graphics path
to select yet.

VTX-HLE by Vortex727 (https://github.com/Vortex727/FUKKO)

FUKKO by Vortex727 (https://github.com/Vortex727/FUKKO)

Adapted from [Eglantine's VTX-HLE port](https://github.com/Eglantine-Community/Eglantine/tree/ac249ccfedcb33022eb8c3a49289e7696c9ef9ce)
by rdenno and contributors, including ShiftX2 fixes by Duck912. The bridge draws on
[nxnative by seedds](https://github.com/seedds/nxnative). See the
[upstream credits](https://github.com/Eglantine-Community/Eglantine/blob/ac249ccfedcb33022eb8c3a49289e7696c9ef9ce/vtx-hle/README.md#credits).
Keep [NOTICE](NOTICE) with every copy of this work.
