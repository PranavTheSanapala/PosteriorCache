const still = matchMedia('(prefers-reduced-motion: reduce)').matches

/** Headings with class "reveal": their words are lit from first to last as they scroll in. */
export function reveal(root = document) {
  const seen = new IntersectionObserver((entries) => entries.forEach((e) => {
    if (!e.isIntersecting) return
    e.target.classList.add('on')
    seen.unobserve(e.target)
  }), { rootMargin: '0px 0px -8% 0px' })
  root.querySelectorAll('.reveal').forEach((h) => {
    const words = h.textContent.trim().split(/\s+/)
    h.replaceChildren(...words.flatMap((w, i) => {
      const span = document.createElement('span')
      span.textContent = w
      span.style.setProperty('--i', i)
      return [span, ' ']
    }))
    seen.observe(h)
  })
}

/**
 * <ol class="steps"><li><button>Title</button><div><p>Text</p></div></li></ol>
 * Walks through itself while on screen and calls onStep(i). A click, or toggle(), stops it.
 */
export function steps(list, onStep, { ms = 6500 } = {}) {
  const items = [...list.children]
  let step = 0, playing = !still, visible = false, timer
  const show = () => {
    clearTimeout(timer)
    list.querySelector('.fill')?.remove()
    items.forEach((li, i) => {
      li.querySelector('button').setAttribute('aria-expanded', i === step)
      li.querySelector('div').inert = i !== step
    })
    if (playing && visible) {
      const fill = document.createElement('span')
      fill.className = 'fill'
      fill.style.animationDuration = `${ms}ms`
      items[step].append(fill)
      timer = setTimeout(() => { step = (step + 1) % items.length; show() }, ms)
    }
    onStep(step)
  }
  items.forEach((li, i) => li.querySelector('button').addEventListener('click', () => { step = i; playing = false; show() }))
  new IntersectionObserver(([e]) => { visible = e.isIntersecting; show() }).observe(list)
  show()
  return { toggle() { playing = !playing; show(); return playing } }
}
