import { lazy } from 'react'
import { WorkspaceEntry } from '../runtime/WorkspaceEntry'

const BlockExplorer = lazy(() =>
  import('./BlockExplorer').then((m) => ({ default: m.BlockExplorer })),
)

/** The lazily opened `#blocks` workspace (runtime R7e). */
export function MicroscalingEntry() {
  return (
    <WorkspaceEntry
      id="blocks"
      summary="Block-scaling workspace · type up to 32 values and see how MXFP4 and NVFP4 store them"
      loading="Loading the block explorer…"
    >
      <BlockExplorer />
    </WorkspaceEntry>
  )
}
