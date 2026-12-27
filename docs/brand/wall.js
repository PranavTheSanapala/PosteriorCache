/**
 * The slat wall: the picture Waitstate and Softmaxx share. Framework-free.
 * The page decides how tall each slat is and how much of it is lit; the wall
 * handles drawing, the sweep, the pointer, resizing and reduced motion.
 */

const PITCH = 15
const GAP = 4

export function createWall(canvas, first) {
  const ctx = canvas.getContext('2d')
  const still = matchMedia('(prefers-reduced-motion: reduce)')
  let view = first
  let width = 0
  let height = 0
  let shown = []
  let frame = 0
  let visible = true
  let last = 0
  let phase = 0
  let pointer = null
  let push = 0

  const count = () => Math.max(1, Math.round(width / PITCH))

  function draw(now, settle) {
    const dt = last ? Math.min(64, now - last) : 16
    last = now
    if (view.sweep) phase = (phase + dt / view.sweep) % 1
    push += ((pointer === null ? 0 : 1) - push) * (settle ? 1 : 0.12)

    const n = count()
    const pitch = width / n
    ctx.clearRect(0, 0, width, height)
    for (let i = 0; i < n; i++) {
      const x = i * pitch
      const target = view.height(i, n)
      const from = shown[i] ?? target
      const base = (shown[i] = settle ? target : from + (target - from) * 0.14)

      let lift = 0
      if (view.sweep && !still.matches) {
        // A hard front with a long tail, so the sweep reads as moving right.
        const behind = phase * (n + 14) - i
        if (behind > -1.5) lift = 0.24 * (behind < 0 ? 1 + behind / 1.5 : Math.exp(-behind / 5))
      }
      if (pointer !== null || push > 0.01) {
        const d = (x + pitch / 2 - (pointer ?? lastPointer)) / (PITCH * 4)
        lift += 0.2 * push * Math.exp(-d * d)
      }

      const h = Math.min(1, base + lift) * height
      const top = height - h
      const w = Math.max(1, pitch - GAP)
      const lit = Math.min(1, Math.max(0, view.lit(i, n)))

      ctx.fillStyle = '#0c0a0b'
      ctx.fillRect(x, top, w, h)
      // Machined edge: a lighter left face gives the slats thickness.
      ctx.fillStyle = 'rgb(255 255 255 / .17)'
      ctx.fillRect(x, top, 1.5, h)
      ctx.fillRect(x, top, w, 1.5)
      if (lit > 0) {
        ctx.fillStyle = '#ffffff'
        ctx.fillRect(x, top, w * lit, h)
      }
    }
  }

  let lastPointer = 0
  const loop = (now) => {
    draw(now, false)
    frame = requestAnimationFrame(loop)
  }
  const start = () => {
    cancelAnimationFrame(frame)
    last = 0
    if (still.matches || !visible) draw(0, true)
    else frame = requestAnimationFrame(loop)
  }

  const resize = new ResizeObserver(() => {
    const ratio = Math.min(2, devicePixelRatio || 1)
    width = canvas.clientWidth
    height = canvas.clientHeight
    canvas.width = Math.round(width * ratio)
    canvas.height = Math.round(height * ratio)
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0)
    shown = []
    if (width > 0) start()
  })
  resize.observe(canvas)

  const onScreen = new IntersectionObserver(([entry]) => {
    visible = entry .isIntersecting
    if (width > 0) start()
  })
  onScreen.observe(canvas)

  const move = (e) => {
    pointer = lastPointer = e.clientX - canvas.getBoundingClientRect().left
  }
  const leave = () => { pointer = null }
  canvas.addEventListener('pointermove', move)
  canvas.addEventListener('pointerleave', leave)
  still.addEventListener('change', start)

  return {
    update(next) {
      view = next
      if (width > 0 && (still.matches || !visible)) draw(0, true)
    },
    destroy() {
      cancelAnimationFrame(frame)
      resize.disconnect()
      onScreen.disconnect()
      canvas.removeEventListener('pointermove', move)
      canvas.removeEventListener('pointerleave', leave)
      still.removeEventListener('change', start)
    },
  }
}
