import { Link, NavLink, Outlet } from 'react-router-dom'
import { ChartBar, Flask, Moon, Ruler, Sun, TreeStructure } from '@phosphor-icons/react'
import { Button } from '@/components/ui/Button'
import { cn } from '@/lib/utils'
import { useTheme } from '@/hooks/useTheme'

const nav = [
  { to: '/', label: '算法地图', icon: TreeStructure },
  { to: '/metrics', label: '评价指标', icon: Ruler },
  { to: '/compare', label: '效果对比', icon: ChartBar },
  { to: '/datasets', label: '数据集', icon: Flask },
]

export function Layout() {
  const { theme, toggle } = useTheme()

  const navItems = nav.map(({ to, label, icon: Icon }) => (
    <NavLink
      key={to}
      to={to}
      className={({ isActive }) =>
        cn(
          'inline-flex min-h-10 shrink-0 items-center gap-1.5 rounded-md px-3 text-sm font-medium transition-colors duration-200',
          isActive
            ? 'bg-primary text-primary-foreground shadow-sm'
            : 'text-muted-foreground hover:bg-muted hover:text-foreground',
        )
      }
    >
      <Icon size={18} aria-hidden />
      <span>{label}</span>
    </NavLink>
  ))

  return (
    <div className="min-h-[100dvh] bg-background">
      <header className="sticky top-0 z-40 border-b border-border bg-card/92 backdrop-blur-md">
        <div className="mx-auto flex min-h-16 max-w-7xl items-center justify-between gap-3 px-4 lg:px-6">
          <Link to="/" className="flex min-w-0 items-center gap-2 font-semibold text-foreground">
            <span className="flex h-8 w-8 shrink-0 items-center justify-center rounded-md bg-primary font-mono text-sm text-primary-foreground">
              RS
            </span>
            <span className="truncate">推荐算法工作台</span>
          </Link>
          <nav className="hidden items-center gap-1 md:flex" aria-label="主导航">
            {navItems}
          </nav>
          <Button
            onClick={toggle}
            variant="outline"
            size="icon"
            className="size-10"
            aria-label={theme === 'dark' ? '切换到浅色模式' : '切换到深色模式'}
          >
            {theme === 'dark' ? <Sun size={18} /> : <Moon size={18} />}
          </Button>
        </div>
        <nav
          className="mx-auto flex max-w-7xl gap-1 overflow-x-auto px-4 pb-3 md:hidden"
          aria-label="移动端主导航"
        >
          {navItems}
        </nav>
      </header>
      <main className="mx-auto max-w-7xl px-4 py-6 lg:px-6 lg:py-8">
        <Outlet />
      </main>
    </div>
  )
}
