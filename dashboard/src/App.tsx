import { Database, Gauge, Images, Route as RouteIcon, ScanEye } from 'lucide-react'
import { useEffect } from 'react'
import { link, useRoute } from './route'
import { DatasetsScreen } from './screens/DatasetsScreen'
import { FramesScreen } from './screens/FramesScreen'
import { GateScreen } from './screens/GateScreen'
import { LoopScreen } from './screens/LoopScreen'
import { QueueScreen } from './screens/QueueScreen'

const SCREENS = [
  { id: '', name: 'Vòng học', icon: RouteIcon, screen: LoopScreen },
  { id: 'khung-hinh', name: 'Khung hình', icon: ScanEye, screen: FramesScreen },
  { id: 'cong-duyet', name: 'Cổng duyệt', icon: Gauge, screen: GateScreen },
  { id: 'anh-de-hoc', name: 'Ảnh để học', icon: Images, screen: QueueScreen },
  { id: 'du-lieu', name: 'Dữ liệu', icon: Database, screen: DatasetsScreen },
]

export default function App() {
  const { screen, query } = useRoute()
  const current = SCREENS.find((s) => s.id === screen) ?? SCREENS[0]!
  useEffect(() => { document.title = `${current.name} · APCL` }, [current.name])
  return (
    <div className="lg:grid lg:min-h-screen lg:grid-cols-[240px_1fr]">
      <a href="#noi-dung" onClick={(e) => { e.preventDefault(); document.getElementById('noi-dung')?.focus() }}
        className="sr-only focus:not-sr-only focus:absolute focus:z-10 focus:m-2 focus:rounded-lg focus:bg-surface focus:px-3 focus:py-2">Đến nội dung</a>
      <aside className="border-b border-line bg-surface lg:border-r lg:border-b-0">
        <div className="lg:sticky lg:top-0 lg:p-4">
          <p className="px-4 pt-4 pb-2 text-base font-medium lg:px-2 lg:pt-2 lg:pb-6">APCL</p>
          <nav aria-label="Màn hình" className="flex gap-0.5 overflow-x-auto px-2 pb-2 lg:flex-col lg:px-0">
            {SCREENS.map(({ id, name, icon: Icon }) => (
              <a key={id} href={link(id)} aria-current={id === current.id ? 'page' : undefined}
                className="flex h-9 shrink-0 items-center gap-2 rounded-lg px-2 text-sm text-ink-2 transition-colors hover:bg-sunken hover:text-ink aria-[current=page]:bg-sunken aria-[current=page]:text-ink">
                <Icon size={16} strokeWidth={1.5} aria-hidden />{name}
              </a>
            ))}
          </nav>
        </div>
      </aside>
      <main id="noi-dung" tabIndex={-1} className="mx-auto w-full max-w-[1440px] min-w-0 px-4 py-6 outline-none lg:px-8 lg:py-8">
        <current.screen key={current.id} query={query} />
      </main>
    </div>
  )
}
