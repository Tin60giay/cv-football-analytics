const assert=require("node:assert"),fs=require("node:fs"),vm=require("node:vm")
const node=()=>({children:[],appendChild(x){this.children.push(x)},classList:{toggle(){}},currentTime:0,clientWidth:750,getContext(){return {fillRect(){}}}})
const els={},bars=[node(),node()]
const document={getElementById:k=>els[k]??=node(),querySelectorAll:()=>bars,createElement:node}
const page=fs.readFileSync("outputs/possession_v3/index.html","utf8")
vm.runInNewContext(page.split("<script>")[1].split("</script>")[0],{document})
assert.equal(els.nav.children.length,7)
els.jumps.children[4].onclick()
assert(els.info.textContent.includes("145")&&els.info.textContent.includes("20.00"))
els.nav.children[0].onclick()
bars[0].onclick({offsetX:90})
assert(els.info.textContent.includes("3.60")&&els.info.textContent.includes("Nghi bóng chết"))
console.log(els.info.textContent)
