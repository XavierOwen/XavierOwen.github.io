#!/usr/bin/env ruby
# frozen_string_literal: true

require "cgi"
require "json"
require "pathname"
require "uri"

ROOT = Pathname(File.expand_path("..", __dir__))
INDEX = JSON.parse(ROOT.join("_data/content-index.json").read(encoding: "UTF-8"))
SITE_URL = "https://XavierOwen.github.io"

def rendered_file(url)
  relative = url.delete_prefix("/")
  candidates = if relative.empty? || relative.end_with?("/")
                 [ROOT.join("_site", relative, "index.html")]
               else
                 [ROOT.join("_site", relative), ROOT.join("_site", "#{relative}.html"), ROOT.join("_site", relative, "index.html")]
               end
  candidates.find(&:file?) || raise("missing rendered article for #{url}")
end

def assert_includes!(html, value, label)
  raise "#{label}: missing #{value}" unless html.include?(value)
end

def decoded_href(html, relation:, hreflang: nil)
  pattern = if hreflang
              /<link rel="#{Regexp.escape(relation)}" hreflang="#{Regexp.escape(hreflang)}" href="([^"]+)">/
            else
              /<link rel="#{Regexp.escape(relation)}" href="([^"]+)">/
            end
  href = html[pattern, 1]
  href && URI::DEFAULT_PARSER.unescape(CGI.unescape_html(href))
end

INDEX.fetch("items").each do |item|
  versions = item.fetch("versions")
  versions.each do |language, version|
    url = version.fetch("url")
    path = rendered_file(url)
    html = path.read(encoding: "UTF-8")

    assert_includes!(html, %(<html lang="#{language}"), path)
    assert_includes!(html, %(data-language-context="article"), path)
    assert_includes!(html, %(data-language-current="#{language}"), path)
    # These are authored verse-to-verse references, not theme-based recommendations.
    if item["content_id"] == "flower-in-the-thorns"
      assert_includes!(html, 'id="when-will-you-bloom"', path)
      assert_includes!(URI::DEFAULT_PARSER.unescape(html), 'href="/note/我曾七次鄙视自己的灵魂#seventh-prayer"', path)
    elsif item["content_id"] == "seven-times-soul-adaptation"
      assert_includes!(html, 'id="seventh-prayer"', path)
      assert_includes!(html, 'href="/notes/flower-in-the-thorns/#when-will-you-bloom"', path)
    end
    canonical_url = decoded_href(html, relation: "canonical")
    raise "#{path}: canonical is not self-referential" unless canonical_url == "#{SITE_URL}#{url}"
    raise "#{path}: expected one main heading" unless html.scan(/<h1\b/).size == 1
    %w[zh en].each do |choice|
      raise "#{path}: missing or duplicate #{choice} UI control" unless html.scan(/data-language-choice="#{choice}"/).size == 1
    end

    if version["language_sections"]
      assert_includes!(html, "data-language-sections", path)
      raise "#{path}: bilingual work shows a missing-translation notice" if html.match?(/<p [^>]*data-language-fallback/)
      toc = html[/<nav class="article-toc".*?<\/nav>/m] || raise("#{path}: missing bilingual TOC")
      sections = html.scan(/<h[23]\b[^>]*\bid="(zh|en)"/).flatten
      raise "#{path}: TOC language order differs from text" unless toc.scan(/href="#(zh|en)"/).flatten == sections
      %w[zh en].each do |section|
        label = CGI.escapeHTML(version.fetch("language_sections").fetch(section))
        assert_includes!(toc, %(href="##{section}">#{label}), path)
        raise "#{path}: missing or duplicate ##{section} heading" unless html.scan(/<h[23]\b[^>]*\bid="#{section}"/).size == 1
      end
    elsif versions.size == 1
      other = language == "zh" ? "en" : "zh"
      assert_includes!(html, %(data-#{other}-available="false"), path)
      assert_includes!(html, language == "zh" ? "中文原文" : "英文原文", path) unless html.include?('class="nest-page"')
    end

    if versions.keys.sort == %w[en zh]
      %w[zh en].each do |alternate_language|
        alternate_url = versions.fetch(alternate_language).fetch("url")
        rendered_alternate_url = decoded_href(html, relation: "alternate", hreflang: alternate_language)
        unless rendered_alternate_url == "#{SITE_URL}#{alternate_url}"
          raise "#{path}: incorrect #{alternate_language} alternate-language URL"
        end
      end
    elsif html.match?(/rel="alternate" hreflang="(?:zh|en)"/)
      raise "#{path}: unpaired article emitted alternate-language metadata"
    end
  end
end

puts "Bilingual article static checks: passed for #{INDEX.fetch('items').length} conceptual items."
