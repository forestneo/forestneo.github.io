# mumu

为「林林一说」设计的 Hugo 主题。首页是可以投喂游鱼的池塘。内页保留 [Zozo](https://github.com/varkai/hugo-theme-zozo) 的单栏阅读和按年归档，配以横排导航、浅灰底色和淡墨山水。

## 本地预览

在站点根目录运行 `hugo server --renderToMemory --disableFastRender`，访问 [localhost:1313](http://localhost:1313/)。站点的部署版本为 Hugo Extended 0.147.9。主题使用 Hugo 自带的资源处理功能，不需要安装前端依赖。

## 常用改动

- 在站点根目录的 `hugo.toml` 修改站名、作者、副标题和主菜单。首页使用 `/posts/`、`/memories/`、`/about/` 三个入口。关于页的正文来自 `content/about/index.md`。
- 在 [shared.css](assets/css/shared.css) 调整基本颜色和字体，在 [mumu.css](assets/css/mumu.css) 调整内页导航、文章、归档与标签页。代码配色由 [highlight.css](assets/css/highlight.css) 定义，需保留 `[markup.highlight]` 下的 `noClasses = false`。
- 在 [pond.html](layouts/partials/pond.html) 修改封面文字。[pond.css](assets/css/pond.css) 定义首页导航与池塘颜色，[pond.js](assets/js/pond.js) 控制游鱼和喂食。系统启用「减少动态效果」时，首页显示静态池塘。栏目插图为 [shore.svg](assets/images/shore.svg)，关于页使用 [pond.svg](assets/images/pond.svg)。
- 文章归档、标签和分类列表默认每页显示 100 条，超过 100 条才显示翻页控件。按年份筛选后，按筛选结果重新分页。可在 `[params]` 下修改 `archivePageSize`。年份和页码保存在网址中，例如 `/posts/?year=2021&page=2`。关闭 JavaScript 后，列表完整显示所有条目。
- 在内页点放大镜或按 `/` 可搜索笔记与随笔的标题和标签。搜索索引由 [search-index.html](layouts/partials/search-index.html) 在构建时生成，浏览器首次打开搜索时才会加载。文章有至少两个一级或二级标题时，正文上方会显示折叠目录。
- 站点的公式渲染沿用根目录下的 `layouts/partials/mathjax.html` 和 Markdown 渲染钩子。页脚社交链接只显示 `[params.social]` 中填写了完整 HTTP 或 HTTPS 地址的条目。

主题保留原作的 [MIT 许可](LICENSE)。感谢 VarKai 及原主题参考的 [Aragaki](https://github.com/PCDotFan/Aragaki)、[菩提树下](https://blog.caicai.me/) 和 [Even](https://github.com/olOwOlo/hugo-theme-even)。
