/** Daylight through blinds on plaster. createLight(canvas), for <canvas class="light" aria-hidden="true"> inside .plaster. */
const SCALE = 0.55
const VERTEX = 'attribute vec2 p; void main() { gl_Position = vec4(p, 0., 1.); }'
const FRAGMENT = `
precision highp float;
uniform float unit; uniform vec2 size; uniform float time; uniform vec2 aim;
float hash(vec2 v) { v = fract(v * vec2(123.34, 456.21)); v += dot(v, v + 45.32); return fract(v.x * v.y); }
float noise(vec2 v) { vec2 i = floor(v), f = fract(v); f = f * f * (3. - 2. * f);
  return mix(mix(hash(i), hash(i + vec2(1, 0)), f.x), mix(hash(i + vec2(0, 1)), hash(i + vec2(1, 1)), f.x), f.y); }
float fbm(vec2 v) { float s = 0., a = .5; for (int i = 0; i < 5; i++) { s += a * noise(v); v = v * 2.03 + 17.; a *= .5; } return s; }
void main() {
  vec2 uv = gl_FragCoord.xy / unit;
  float across = gl_FragCoord.x / size.x;
  // Plaster: broad trowel marks plus fine grain, lit from the upper left.
  vec2 w = uv * vec2(3., 5.);
  float warp = fbm(w) * 1.6;
  float relief = fbm(w * 2.2 + warp) - fbm(w * 2.2 + vec2(.02, -.03) + warp);
  float grain = noise(gl_FragCoord.xy * .9) - .5;
  // The window lies on the wall as a slanted grid that fans out with distance.
  vec2 q = uv - vec2(.1, .5) + aim * .02 + vec2(sin(time * .21) * .05, cos(time * .13) * .02);
  q += (noise(uv * 2.4) - .5) * .01;
  float fan = 1. + across * .5;
  float along = (q.y + q.x * .52) * 13. / fan + time * .045;
  float blur = mix(.05, .30, smoothstep(0., 1.05, across));
  float slat = abs(fract(along) - .5) * 2.;
  float light = smoothstep(.44 - blur, .44 + blur, slat);
  // The frame's uprights, and the edge of the window.
  float upright = abs(fract(q.x * .95 - q.y * .22 + .2) - .5) * 2.;
  light *= smoothstep(.012, .012 + blur * .16, upright);
  float edge = smoothstep(-.10, .34, q.y + across * .1) * smoothstep(-.12, .35, across);
  // Clouds pass now and then.
  light *= edge * (.78 + .22 * sin(time * .17 + 1.));
  vec3 shade = vec3(.868, .857, .834), sun = vec3(.985, .975, .945);
  vec3 c = mix(shade, sun, light) + relief * .5 + grain * .022;
  gl_FragColor = vec4(c, 1.);
}`

export function createLight(canvas) {
    const still = matchMedia('(prefers-reduced-motion: reduce)').matches
    const gl = canvas.getContext('webgl', { antialias: false, powerPreference: 'low-power' })
    if (!gl) return // The plaster colour behind the canvas stands in.
    const program = gl.createProgram()
    for (const [type, source] of [[gl.VERTEX_SHADER, VERTEX], [gl.FRAGMENT_SHADER, FRAGMENT]]) {
      const shader = gl.createShader(type)
      gl.shaderSource(shader, source)
      gl.compileShader(shader)
      gl.attachShader(program, shader)
    }
    gl.bindAttribLocation(program, 0, 'p')
    gl.linkProgram(program)
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) return
    gl.useProgram(program)
    gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer())
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW)
    gl.enableVertexAttribArray(0)
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0)
    const uniform = (name) => gl.getUniformLocation(program, name)
    const [unit, size, time, aim] = [uniform('unit'), uniform('size'), uniform('time'), uniform('aim')]

    let frame = 0
    let last = -1000
    let visible = true
    const target = { x: 0, y: 0 }
    const lean = { x: 0, y: 0 }
    const draw = (now) => {
      gl.uniform1f(unit, 620 * SCALE)
      gl.uniform2f(size, canvas.width, canvas.height)
      gl.uniform1f(time, now / 1000 + 20)
      gl.uniform2f(aim, lean.x, lean.y)
      gl.drawArrays(gl.TRIANGLES, 0, 3)
    }
    // Light moves slowly, so 30 frames a second is plenty.
    const loop = (now) => {
      frame = requestAnimationFrame(loop)
      if (now - last < 32) return
      last = now
      lean.x += (target.x - lean.x) * 0.05
      lean.y += (target.y - lean.y) * 0.05
      draw(now)
    }
    const run = () => {
      cancelAnimationFrame(frame)
      if (still || !visible) draw(0)
      else frame = requestAnimationFrame(loop)
    }
    const resize = new ResizeObserver(() => {
      canvas.width = Math.max(1, Math.round(canvas.clientWidth * SCALE))
      canvas.height = Math.max(1, Math.round(canvas.clientHeight * SCALE))
      gl.viewport(0, 0, canvas.width, canvas.height)
      run()
    })
    resize.observe(canvas)
    const seen = new IntersectionObserver(([entry]) => { visible = entry.isIntersecting; run() })
    seen.observe(canvas)
    const move = (e) => {
      target.x = e.clientX / innerWidth - 0.5
      target.y = 0.5 - e.clientY / innerHeight
    }
    addEventListener('pointermove', move, { passive: true })
}
